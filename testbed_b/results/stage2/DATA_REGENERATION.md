# S1d data regeneration, 9 Dec 2026

`experiments/gen_diverse_all.sh` completed with exit code 0 on Polaris.

`sha256sum -c DATA_SHA256_DIV.txt` FAILED for all 8 files. This is a version-level
regeneration difference, not a code change: `experiments/gen_diverse.py` is unchanged since
the checksum commit b218199, and the script forces `torch.set_num_threads(2)`. The runtime
here is torch 2.8.0 and numpy 2.2.6; requirements.txt specifies torch 2.15.0 and numpy 2.5.3.
Per HANDOFF.md, version-level differences are acceptable when the protocol is rerun end to end,
which was done for S1d. The reference checksum file was not modified.

Checksums of the regenerated files:
a89d67ea7b6b7516ac07117b4cf0e2c558b4169f05290b6817bab0c63a331400  div_galewsky_test.npy
e7184cd07ececc24f203ac3285f51b7610aec0b3c1621fd5902c88852547009c  div_galewsky_train.npy
5c79f8f82a28424fb3395e63a9e3f3c6fe4d2f744387dc21579e517c4e3b6e03  div_geo_test.npy
256e5940725fca9a273a61db616be1bfbb5470ef2d1b27a65525a5e39172e45b  div_geo_train.npy
b9d6d9d57618303a29d984c1c00e481b3aa53eaebcf282483423232e57c12b85  div_rh_test.npy
16d35a611e1ea2801b2e356cd701f28d71abe9bdcc2c8161bcc5daba2bb529d5  div_rh_train.npy
df7fa3edee4620eb6afddd076a5cb041e08e5d315c22cd1a0b5400d345341d9d  div_slope_test.npy
0de1f16cf079e5840e3b965a6c9a1cafc55970d1add63c76ff6b685b5d7a739b  div_slope_train.npy
