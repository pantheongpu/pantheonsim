| mode | kernel | different results over 5 runs at each of 1, 2, 3, 6 threads | |
| --- | --- | ---: | --- |
| simple | independent | 1 | must be 1 |
| simple | intsum | 1 | must be 1 |
| simple | ordered | 16 | not checked: follows the order of the blocks on several threads (one thread: 1) |
| turbo | independent | 1 | must be 1 |
| turbo | intsum | 1 | must be 1 |
| turbo | ordered | 16 | must be 1 |

**FAILED: turbo ordered: 16 different results (1aa71fe1b11a8684, 2723a7e0a937853d, 27e4f370d3cbb753, 2c42d10ce326b452, 39d164e0fc17e284, 5055e5edfdf4913d, 5be8ce1e90f644bd, 65f13725027d8a52, 70a153c7af56903d, 7100e854ee574c52, a1de79495488e93d, adc6b5d9c7f31fd2, b76c3ede5b60fb53, c1f4796e26139f53, ce2d249d00f93584, e2e077984579423d); turbo ordered is not simple's at one thread**
