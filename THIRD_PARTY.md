# Third-party components

| Component | Source | License / handling |
|---|---|---|
| Ultralytics YOLO | https://github.com/ultralytics/ultralytics | AGPL-3.0; installed dependency; official player weights downloaded separately |
| supervision / ByteTrack | https://github.com/roboflow/supervision | MIT; pinned 0.26.1 for its ByteTrack API |
| PBV player detector v1 | [Model card](MODEL_CARD.md) / GitHub `models-v1` release | YOLO11n-derived research checkpoint; published SportsMOT DEV-box training only; pinned SHA-256, no weights in Git |
| KaliCalib network | https://github.com/CEA-LIST/KaliCalib/tree/3b3f52b59e8e38e155ba7e9c681281d44748c173 | CeCILL-2.1; unmodified network under `src/playbookvision/vendor/kalicalib/` with its full license |
| KaliCalib train-only model | Same upstream, `models/model_test.pth` | Published alongside the CeCILL-2.1 research code; downloaded separately with pinned SHA-256; no weights in this repo |
| TrackEval | https://github.com/JonathonLuiten/TrackEval | MIT; evaluation-only external checkout; pinned experiment revision in the reports |
| SportsMOT | https://github.com/MCG-NJU/SportsMOT | CC BY-NC 4.0; noncommercial research data, attribution required; original repository additionally restricts dataset redistribution |

KaliCalib: Adrien Maglo, Astrid Orcesi, and Quoc Cuong Pham, *KaliCalib: A Framework for Basketball Court Registration*, ACM MMSports 2022, https://arxiv.org/abs/2209.07795. The runtime uses its planar grid and train-only checkpoint; it does not copy the original mean-camera fallback or treat model predictions as human annotations.

SportsMOT: Yutao Cui, Chenkai Zeng, Xiaoyu Zhao, Yichun Yang, Gangshan Wu, and Limin Wang, *SportsMOT: A Large Multi-Object Tracking Dataset in Multiple Sports Scenes*, ICCV 2023, https://arxiv.org/abs/2304.05170.

The optional research probes for other public court models retain source references in their scripts and external manifests. Those models were not selected as defaults, and their weights are not redistributed. These notices do not sublicense upstream datasets or broadcast rights.
