"""Minimal AMDGPU code-object reader: ELF64 sections/symbols, the NT_AMDGPU_METADATA
(MessagePack) note, and kernel descriptors (.kd).  No dependencies."""
import struct

# ---- MessagePack (just enough for the amdhsa metadata) -----------------------------
def _mp(b, i):
    t = b[i]; i += 1
    if t <= 0x7f: return t, i
    if t >= 0xe0: return t - 256, i
    if 0x80 <= t <= 0x8f: return _map(b, i, t & 15)
    if 0x90 <= t <= 0x9f: return _arr(b, i, t & 15)
    if 0xa0 <= t <= 0xbf: n = t & 31; return b[i:i+n].decode(), i + n
    if t == 0xc0: return None, i
    if t == 0xc2: return False, i
    if t == 0xc3: return True, i
    if t in (0xc4, 0xc5, 0xc6):
        w = {0xc4: 1, 0xc5: 2, 0xc6: 4}[t]; n = int.from_bytes(b[i:i+w], 'big'); i += w
        return bytes(b[i:i+n]), i + n
    if t == 0xca: return struct.unpack('>f', b[i:i+4])[0], i + 4
    if t == 0xcb: return struct.unpack('>d', b[i:i+8])[0], i + 8
    if 0xcc <= t <= 0xcf:
        w = 1 << (t - 0xcc); return int.from_bytes(b[i:i+w], 'big'), i + w
    if 0xd0 <= t <= 0xd3:
        w = 1 << (t - 0xd0); return int.from_bytes(b[i:i+w], 'big', signed=True), i + w
    if t in (0xd9, 0xda, 0xdb):
        w = {0xd9: 1, 0xda: 2, 0xdb: 4}[t]; n = int.from_bytes(b[i:i+w], 'big'); i += w
        return b[i:i+n].decode(), i + n
    if t in (0xdc, 0xdd):
        w = 2 if t == 0xdc else 4; n = int.from_bytes(b[i:i+w], 'big'); return _arr(b, i + w, n)
    if t in (0xde, 0xdf):
        w = 2 if t == 0xde else 4; n = int.from_bytes(b[i:i+w], 'big'); return _map(b, i + w, n)
    raise ValueError("msgpack type 0x%x" % t)
def _arr(b, i, n):
    out = []
    for _ in range(n):
        v, i = _mp(b, i); out.append(v)
    return out, i
def _map(b, i, n):
    out = {}
    for _ in range(n):
        k, i = _mp(b, i); v, i = _mp(b, i); out[k] = v
    return out, i
def msgpack_loads(b): return _mp(bytes(b), 0)[0]

# ---- ELF -------------------------------------------------------------------------
class CodeObject:
    def __init__(self, data):
        self.data = data
        assert data[:4] == b'\x7fELF' and data[4] == 2, "not an ELF64 (is it a clang offload bundle? use --no-gpu-bundle-output)"
        self.e_machine = struct.unpack_from('<H', data, 18)[0]
        self.e_flags = struct.unpack_from('<I', data, 48)[0]
        shoff, = struct.unpack_from('<Q', data, 40)
        shentsize, shnum, shstrndx = struct.unpack_from('<HHH', data, 58)
        secs = []
        for k in range(shnum):
            n, ty, fl, addr, off, size, link, info, al, es = struct.unpack_from('<IIQQQQIIQQ', data, shoff + k * shentsize)
            secs.append(dict(name_off=n, type=ty, flags=fl, addr=addr, off=off, size=size, link=link, info=info, entsize=es))
        stro = secs[shstrndx]['off']
        for s in secs:
            e = data.index(b'\0', stro + s['name_off']); s['name'] = data[stro + s['name_off']:e].decode()
        self.sections = {s['name']: s for s in secs}
        self.syms = {}
        for sn in ('.dynsym', '.symtab'):
            if sn not in self.sections: continue
            s = self.sections[sn]; strs = secs[s['link']]['off']
            for j in range(s['size'] // 24):
                nm, info, oth, shndx, val, sz = struct.unpack_from('<IBBHQQ', data, s['off'] + 24 * j)
                e = data.index(b'\0', strs + nm); name = data[strs + nm:e].decode()
                if name: self.syms.setdefault(name, dict(value=val, size=sz, shndx=shndx))
        self.metadata = self._metadata()
        self.arch = self._arch()

    def _arch(self):
        m = self.e_flags & 0xff
        return {0x36: 'gfx1030', 0x37: 'gfx1031'}.get(m, 'mach_0x%x' % m)

    def _metadata(self):
        s = self.sections['.note']; d = self.data; o = s['off']; end = o + s['size']
        while o < end:
            nsz, dsz, ty = struct.unpack_from('<III', d, o); o += 12
            name = d[o:o + nsz].rstrip(b'\0'); o += (nsz + 3) & ~3
            desc = d[o:o + dsz]; o += (dsz + 3) & ~3
            if name == b'AMDGPU' and ty == 32:
                return msgpack_loads(desc)
        raise ValueError("no NT_AMDGPU_METADATA note")

    def vaddr_bytes(self, vaddr, n):
        for s in self.sections.values():
            if s['addr'] <= vaddr < s['addr'] + s['size'] and s['type'] != 8:
                o = s['off'] + vaddr - s['addr']; return self.data[o:o + n]
        raise ValueError("vaddr 0x%x not in a section" % vaddr)

    def kernel(self, name):
        md = next(k for k in self.metadata['amdhsa.kernels'] if k['.name'] == name)
        kd = self.vaddr_bytes(self.syms[name + '.kd']['value'], 64)
        gseg, pseg, kasz = struct.unpack_from('<III', kd, 0)
        entry_off, = struct.unpack_from('<q', kd, 16)
        rsrc3, rsrc1, rsrc2, props = struct.unpack_from('<IIIH', kd, 44)
        entry = self.syms[name + '.kd']['value'] + entry_off
        return dict(name=name, md=md, entry=entry, lds_bytes=gseg, private_bytes=pseg, kernarg_size=kasz,
                    rsrc1=rsrc1, rsrc2=rsrc2, rsrc3=rsrc3, props=props)

    @staticmethod
    def ptx_name(name):
        """PTX identifiers cannot contain '.', e.g. clang's __const.kernel.table; the shim applies the same mapping."""
        return ''.join(c if (c.isalnum() or c in '_$') else '_' for c in name)
    def data_symbols(self):
        """Device globals: OBJECT symbols in data sections (not kernel descriptors).  name -> (vaddr, size, section name)."""
        out = {}
        secs = list(self.sections.values())
        for name, sy in self.syms.items():
            if name.endswith('.kd') or name.startswith('__hip_cuid') or sy['size'] == 0 or sy['shndx'] in (0, 0xfff1): continue
            sec = next((x for x in secs if x['addr'] <= sy['value'] < x['addr'] + max(x['size'], 1) and x['name'] in ('.rodata', '.data', '.bss', '.hip_fatbin')), None)
            if sec is None: continue
            if sec['name'] == '.rodata' and any(k.get('.symbol') == name for k in self.metadata['amdhsa.kernels']): continue
            out[name] = (sy['value'], sy['size'], sec['name'])
        return out
    def data_symbol_at(self, vaddr):
        for name, (v, sz, sec) in self.data_symbols().items():
            if v <= vaddr < v + sz: return name, vaddr - v
        return None
    def symbol_init(self, name):
        v, sz, sec = self.data_symbols()[name]
        return None if sec == '.bss' else bytes(self.vaddr_bytes(v, sz))

    def kernel_names(self):
        return [k['.name'] for k in self.metadata['amdhsa.kernels']]
