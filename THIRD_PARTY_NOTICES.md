# Third-party source snapshots

This repository includes selected upstream files, not upstream Git history. Versions and exact file hashes are in `manifests/sources.json` and each snapshot's `UPSTREAM.json`.

- `third_party/vpp2`: https://github.com/roboterax/video-prediction-policy-2, commit `a103a1e1784d3e45014549a82238894d3ed85959`. Original source/configuration, MIT license, citation and upstream third-party notices retained. No local source changes.
- `third_party/libero`: https://github.com/Lifelong-Robot-Learning/LIBERO, commit `8f1084e3132a39270c3a13ebe37270a43ece2a01`. Original source, task definitions and initial states retained with upstream license. Local compatibility patch sets `torch.load(..., weights_only=False)` for trusted official initial states and adds an empty outer `libero/__init__.py`. The diff is recorded alongside the snapshot. Simulation assets are separately fetched and checked against `manifests/libero_assets.json`.

Downloaded weights and datasets retain their own licenses and are not distributed in this Git repository. Vendoring does not change ownership or license of upstream files. No new license grant is inferred for GazeWAM's original work.
