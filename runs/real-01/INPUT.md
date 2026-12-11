# SportsMOT input acquisition — blocked

No usable source was selected under the requested selection/access conditions. No basketball frame/GT payload was downloaded. The source check was run twice using `scripts/check_sportsmot_sources.py`; evidence is saved on the external drive:

- `/Volumes/Untitled/playbookvision-data/sportsmot/acquisition-check-1.json`
- `/Volumes/Untitled/playbookvision-data/sportsmot/acquisition-check-2.json`

| Source, in requested order | Result |
| --- | --- |
| Hellfire98/sportsmot | Required `splits_txt/basketball.txt` and its directory API both return HTTP 404 |
| Lekim89/sportsmot | Same required-file and directory HTTP 404 errors |
| MCG-NJU/SportsMOT | Not attempted: no existing HF login; user restricted this source to an existing login |

The successful root tree requests show mixed-sport frame collections without the required sport-category map. No sport was inferred and no unofficial category list was invented. See [NEEDS_HUMAN.md](../../NEEDS_HUMAN.md) for exact URLs and response bodies.

## Size and integrity

This attempt downloaded **0 dataset files / 0 dataset payload bytes**, as recorded in both acquisition checks. JSON source-check records are metadata evidence, not acquired footage. Response SHA-256 values are present in those records. There is no acquired-frame/GT checksum manifest to validate, no MP4 conversion, and no measured duration/FPS/resolution for a selected basketball sequence.

The existing `data/sample.mp4` is the previous synthetic fixture and was not modified or substituted. Earlier local parquet artifacts under this run name are not SportsMOT results.

## License and attribution reference

The requested research dataset is described as **CC BY-NC 4.0**, requiring attribution and noncommercial use. The [official project](https://github.com/MCG-NJU/SportsMOT#terms) additionally states that dataset redistribution requires prior written permission. No dataset redistribution or posting was performed. The [first mirror card](https://huggingface.co/datasets/Hellfire98/sportsmot) identifies itself as a convenience mirror; its documented example layout did not establish that the required files actually existed.

Citation: Yutao Cui, Chenkai Zeng, Xiaoyu Zhao, Yichun Yang, Gangshan Wu, and Limin Wang. *SportsMOT: A Large Multi-Object Tracking Dataset in Multiple Sports Scenes*. ICCV 2023. [Paper](https://arxiv.org/abs/2304.05170).

Planned video credit, if acquisition/evaluation later succeeds: “Footage: SportsMOT (Cui et al., ICCV 2023), CC BY-NC 4.0.”
