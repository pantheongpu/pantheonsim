// What the kernel does with a small alternate signal stack around the AMX permission request.
#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/auxv.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <pthread.h>
#ifndef AT_MINSIGSTKSZ
#define AT_MINSIGSTKSZ 51
#endif
static int req(void) { return syscall(SYS_arch_prctl, 0x1023, 18) == 0 ? 0 : errno; }
static int alt(size_t n) {
  stack_t s = {.ss_sp = malloc(n), .ss_size = n, .ss_flags = 0};
  return sigaltstack(&s, NULL) == 0 ? 0 : errno;
}
static void* thr(void* p) {
  size_t n = (size_t)p;
  printf("  other thread: sigaltstack(%zu) -> %s\n", n, strerror(alt(n)));
  return NULL;
}
static volatile int got;
static void h(int s) { (void)s; got = 1; }
int main(int argc, char** argv) {
  const char* mode = argc > 1 ? argv[1] : "perm-first";
  size_t n = argc > 2 ? strtoul(argv[2], 0, 0) : 8192;
  unsigned long perm = 0;
  printf("MINSIGSTKSZ(header)=%d SIGSTKSZ=%d AT_MINSIGSTKSZ=%lu sysconf(_SC_MINSIGSTKSZ)=%ld\n", (int)MINSIGSTKSZ, (int)SIGSTKSZ, getauxval(AT_MINSIGSTKSZ),
         sysconf(_SC_MINSIGSTKSZ));
  if (!strcmp(mode, "perm-first")) {
    printf("request -> %s\n", strerror(req()));
    printf("sigaltstack(%zu) after the request -> %s\n", n, strerror(alt(n)));
  } else if (!strcmp(mode, "alt-first")) {
    printf("sigaltstack(%zu) before the request -> %s\n", n, strerror(alt(n)));
    printf("request -> %s\n", strerror(req()));
  } else if (!strcmp(mode, "thread-alt-first")) {   // another thread holds the small stack
    pthread_t t; pthread_create(&t, 0, thr, (void*)n); pthread_join(t, 0);   // (the thread is gone: its stack does not count)
    printf("request (thread exited) -> %s\n", strerror(req()));
  } else if (!strcmp(mode, "none")) {
    printf("sigaltstack(%zu), no request -> %s\n", n, strerror(alt(n)));
  }
  syscall(SYS_arch_prctl, 0x1022, &perm);
  printf("permitted xfeatures 0x%lx (bit 18 = tile data: %s)\n", perm, (perm >> 18) & 1 ? "yes" : "no");
  // does a signal on the alternate stack still work?
  struct sigaction sa; memset(&sa, 0, sizeof sa); sa.sa_handler = h; sa.sa_flags = SA_ONSTACK; sigaction(SIGUSR1, &sa, 0);
  raise(SIGUSR1);
  printf("signal on the alternate stack delivered: %d\n", got);
  return 0;
}
