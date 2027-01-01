// probe_tables.c: ask the real driver for every export table UUID we know of and print what comes back (size word, pointer count).
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
typedef int (*GET)(const void**, const unsigned char*);
static int hex(const char* s, unsigned char* o) { for (int i = 0; i < 16; i++) { unsigned v; sscanf(s + 2 * i, "%2x", &v); o[i] = v; } return 0; }
int main() {
  void* h = dlopen("libcuda.so.1", RTLD_NOW);
  GET get = (GET)dlsym(h, "cuGetExportTable");
  ((int (*)(unsigned))dlsym(h, "cuInit"))(0);
  const char* ids[] = {"f8cff95121468b4eb9e2fb469e7c0dd9", "6bd5fb6c5bf4e74a8987d93912fd9df9", "a094798c2e742e7493f20800200c0a66", "42d85a8123f6cb478298f6e78a3aecdc",
    "c693336e1121df11a8c368f355d89593", "263e88607cd2614392f6bbd5006dfa7e", "d4082055bde6704b8d34ba123c66e1f2",
    "0ca50b8c1004929a89a7d0df10e77286", "195bcbf4d67d024aacc51d29cea631ae", "b10541e1f7c7c74a9f64f223be99f1e2", "dd9e98a4f410484499b0e2aeb7b432b5",
    "00112233445566778899aabbccddeeff"};
  for (unsigned i = 0; i < sizeof ids / sizeof *ids; i++) {
    unsigned char u[16]; hex(ids[i], u);
    const void* t = 0; int r = get(&t, u);
    printf("%s rc=%d table=%s", ids[i], r, t ? "yes" : "null");
    if (t) { unsigned long w = ((unsigned long*)t)[0]; printf(" word0=0x%lx", w); }
    printf("\n");
  }
  return 0;
}
