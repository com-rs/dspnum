# dspnum-core

[![crates.io](https://img.shields.io/crates/v/dspnum-core.svg)](https://crates.io/crates/dspnum-core)
[![docs.rs](https://img.shields.io/docsrs/dspnum-core)](https://docs.rs/dspnum-core)

Part of dspnum, the numerical foundation of comnum and sennum. Layer 0: the complex sample type, the multi-stream `Signal`, the unit newtypes (`Db`, `Hertz`, `Seconds`) and the decibel conversions, the seeded generator `SimRng` (xoshiro256\*\*, one stream per trial) and the error type.

The API is documented on [docs.rs/dspnum-core](https://docs.rs/dspnum-core), with the formula that every
item implements.

## Licence

MIT or Apache-2.0, at your option (`LICENSE-MIT`, `LICENSE-APACHE`, shipped in the
package).
