# UNSAFE LEGACY EXPERIMENTS — NOT FOR PRODUCTION

Files in this directory are retained only to preserve the audit trail. They are
not valid SAMBUT evidence and must never be imported by the production data,
training, evaluation, packaging, or inference path.

The quarantined scripts contain one or more disqualifying behaviours:

- generated kinematic motion presented as sign-language samples;
- synthetic signer identifiers presented like human participants;
- hard-coded video URLs and timestamps without verified labels or permission;
- obsolete YA/TIDAK/TOLONG/SAKIT/TERIMA_KASIH assumptions;
- automatic augmentation before a leakage-safe split; and
- duplicated training/package logic that does not emit the production bundle
  contract.

No output produced by these files may be counted as linguistic ground truth,
human data, BISINDO validation, model evidence, or competition progress.

The only supported R0 path is documented in the repository root README and
uses a traceable sign-definition manifest, consented human recordings, the
production landmark extractor, an explicit sample manifest, leakage-safe
splits, held-out evaluation, OOD calibration, and the production bundle loader.
