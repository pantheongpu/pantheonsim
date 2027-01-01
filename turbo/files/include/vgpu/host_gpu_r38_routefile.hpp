// Round 38 part T (patch 0231, docs/routefile-r38.md): VGPU_HOST_GPU_ROUTEFILE, on unless set to 0 (or VGPU_HOST_GPU_DEFAULTS=0): the router's table, <hex>.route3 (.route2), read and
// written by the record.
//
// What was. Every program's records are in one file. A run read and parsed the whole file at its start and again at each save (each checkpoint, some fifteen a run), and wrote it whole.
// The file gains a record for every new command line, and nothing left it: with 4000 records a run of 1.4 s took 5.3. At 4097 the reader left the 4097th record's first line out, took the
// record's next line for damage and dropped everything: every program's next run was a first run. Any one bad line did the same.
//
// With the switch on.
//  - The format is the same, and so are the files' names: an older file is read as it is, and an older build reads what this writes (it writes the records back in no order, so what was
//    used last is not known any more; nothing else is lost).
//  - The file's order says what was used last: a run puts its own record at the end. There is no stamp.
//  - The file is split into records by their keys; only the records asked for are parsed. A line that belongs to no record is dropped, and a record that does not parse is as if it
//    were not there: the others stay. (Another program's damaged record is not looked at: its own program replaces it.)
//  - At a write, the records not touched are copied as they are, and past kKeep the first ones go. Nothing is written when nothing changed.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include <unistd.h>

#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/host_gpu_r28_route2.hpp"

namespace vgpu::hostgpu::r38rf {

inline constexpr size_t kKeep = 512;                  // records; under the 4096 at which an older build drops a file
inline constexpr long kReadMax = 64l << 20;           // of a longer file only its end, the records used last

template <typename Get>
bool on_with(Get get) {
  const char* v = r28_env_with("VGPU_HOST_GPU_ROUTEFILE", get);
  return v && *v && std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0;
}
inline bool on() { return on_with([](const char* n) -> const char* { return std::getenv(n); }); }

inline const char* magic(bool r3) { return r3 ? r28route2::kTable3Magic : r28route2::kTable2Magic; }

// A line's key: "<letter> <16 hex digits> ...". False: it is not a record's line.
inline bool line_key(const char* p, size_t n, uint64_t* key) {
  if (n < 19 || p[0] < 'A' || p[0] > 'Z' || p[1] != ' ' || p[18] != ' ') return false;
  uint64_t k = 0;
  for (int i = 2; i < 18; ++i) {
    const char c = p[i];
    const int d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
    if (d < 0) return false;
    k = k << 4 | static_cast<uint64_t>(d);
  }
  *key = k;
  return true;
}

struct Block {
  uint64_t key = 0;
  size_t at = 0, n = 0;   // its lines in the text
};

// The records of `text`, in its order, a key's last one only. Without the magic line at `begin` 0, none.
inline std::vector<Block> split(const std::string& text, bool r3, bool cut = false) {
  std::vector<Block> v;
  const std::string head = std::string(magic(r3)) + "\n";
  size_t pos = 0;
  if (!cut) {
    if (text.compare(0, head.size(), head) != 0) return v;
    pos = head.size();
  }
  bool open = false;   // the line before belonged to v.back()
  while (pos < text.size()) {
    const void* nl = std::memchr(text.data() + pos, '\n', text.size() - pos);
    if (!nl) break;   // (a line that was not written to its end)
    const size_t end = static_cast<size_t>(static_cast<const char*>(nl) - text.data()) + 1;
    uint64_t key = 0;
    if (!line_key(text.data() + pos, end - pos, &key)) open = false;
    else if (text[pos] == 'R') {
      v.push_back({key, pos, end - pos});
      open = true;
    } else if (open && v.back().key == key) v.back().n += end - pos;
    else open = false;
    pos = end;
  }
  if (v.size() > 1) {   // (a key twice: the later one)
    std::vector<std::pair<uint64_t, size_t>> k(v.size());
    for (size_t i = 0; i < v.size(); ++i) k[i] = {v[i].key, i};
    std::sort(k.begin(), k.end());
    std::vector<char> out(v.size(), 0);
    bool any = false;
    for (size_t i = 0; i + 1 < k.size(); ++i)
      if (k[i].first == k[i + 1].first) out[k[i].second] = 1, any = true;
    if (any) {
      size_t w = 0;
      for (size_t i = 0; i < v.size(); ++i)
        if (!out[i]) v[w++] = v[i];
      v.resize(w);
    }
  }
  return v;
}

// One record's lines, as format_table2 writes them.
inline std::string lines(uint64_t key, const r28route2::Record2& r, bool r3) {
  r28route2::Table2 t;
  t.emplace(key, r);
  return r28route2::format_table2(t, r3).substr(std::strlen(magic(r3)) + 1);
}

// The table for one look or one save. With the switch off it is read_table2 and write_table2, as before.
class File {
 public:
  File(const std::string& path, bool r3, bool on) : path_(path), r3_(r3), on_(on) {
    if (on_) load();
    else t_ = r28route2::read_table2(path_, r3_);
  }
  // From a text (tests).
  static File of(std::string text, bool r3) {
    File f(r3);
    f.text_ = std::move(text);
    f.blocks_ = split(f.text_, r3);
    return f;
  }
  size_t size() const { return on_ ? blocks_.size() : t_.size(); }
  // The record of `key`, null when there is none (or it is damaged). The pointer holds until put or erase of the key.
  const r28route2::Record2* find(uint64_t key) {
    if (const auto it = t_.find(key); it != t_.end()) return &it->second;
    if (!on_) return nullptr;
    for (const Block& b : blocks_)
      if (b.key == key) {
        r28route2::Table2 one;
        if (!r28route2::parse_table2(std::string(magic(r3_)) + "\n" + text_.substr(b.at, b.n), &one, r3_)) return nullptr;
        const auto it = one.find(key);
        return it == one.end() ? nullptr : &(t_[key] = std::move(it->second));
      }
    return nullptr;
  }
  // The record of `key`, to be changed: a new one when there is none.
  r28route2::Record2& edit(uint64_t key) {
    if (on_) {
      (void)find(key);
      changed_.push_back(key);
    }
    return t_[key];
  }
  void erase(uint64_t key) {
    t_.erase(key);
    blocks_.erase(std::remove_if(blocks_.begin(), blocks_.end(), [&](const Block& b) { return b.key == key; }), blocks_.end());
  }
  // The text to be written: what was not changed as it was, then what was, in the order of its last change, the last kKeep records of it all.
  std::string text() const {
    std::vector<uint64_t> last;
    for (auto i = changed_.rbegin(); i != changed_.rend(); ++i)
      if (t_.count(*i) && std::find(last.begin(), last.end(), *i) == last.end()) last.push_back(*i);
    if (last.size() > kKeep) last.resize(kKeep);
    std::reverse(last.begin(), last.end());
    std::vector<const Block*> stay;
    for (const Block& b : blocks_)
      if (std::find(last.begin(), last.end(), b.key) == last.end()) stay.push_back(&b);
    const size_t room = kKeep - last.size(), from = stay.size() > room ? stay.size() - room : 0;
    std::string s = std::string(magic(r3_)) + "\n";
    for (size_t i = from; i < stay.size(); ++i) s.append(text_, stay[i]->at, stay[i]->n);
    for (uint64_t k : last) s += lines(k, t_.at(k), r3_);
    return s;
  }
  bool write(const std::string& dir) const {
    if (!on_) return r28route2::write_table2(dir, path_, t_, r3_);
    const std::string s = text();
    if (s == text_) return true;
    if (!r27::make_dirs(dir)) return false;
    const std::string tmp = path_ + ".tmp." + std::to_string(static_cast<long>(::getpid()));
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(s.data(), 1, s.size(), f) == s.size();
    if (std::fclose(f) != 0 || !ok || std::rename(tmp.c_str(), path_.c_str()) != 0) {
      ::unlink(tmp.c_str());
      return false;
    }
    return true;
  }

 private:
  explicit File(bool r3) : r3_(r3), on_(true) {}
  void load() {
    FILE* f = std::fopen(path_.c_str(), "rb");
    if (!f) return;
    long n = std::fseek(f, 0, SEEK_END) == 0 ? std::ftell(f) : -1;
    const bool cut = n > kReadMax;
    if (n > 0 && std::fseek(f, cut ? n - kReadMax : 0, SEEK_SET) == 0) {
      text_.resize(static_cast<size_t>(cut ? kReadMax : n));
      text_.resize(std::fread(text_.data(), 1, text_.size(), f));
    }
    std::fclose(f);
    blocks_ = split(text_, r3_, cut);
  }

  std::string path_, text_;
  bool r3_ = false, on_ = false;
  std::vector<Block> blocks_;
  r28route2::Table2 t_;               // off: the table; on: the records parsed or made
  std::vector<uint64_t> changed_;     // the keys asked for by edit, in order
};

}  // namespace vgpu::hostgpu::r38rf
