| mode | kernel | different results over 5 runs at each of 1, 2, 3, 6 threads | |
| --- | --- | ---: | --- |
| simple | independent | 1 | must be 1 |
| simple | intsum | 1 | must be 1 |
| simple | ordered | 16 | not checked: follows the order of the blocks on several threads (one thread: 1) |
| turbo | independent | 1 | must be 1 |
| turbo | intsum | 1 | must be 1 |
| turbo | ordered | 1 | must be 1 |

**Turbo gave one result per kernel on every run and thread count; simple did wherever it must.**
