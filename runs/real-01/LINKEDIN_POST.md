I built PlaybookVision to turn basketball broadcasts into player trajectories.

This open-source Python research pipeline tracks players, groups jersey colors, and estimates positions on a 2D court. It accepts MP4/MOV inputs, runs locally, and caches stages. Calibration can abstain rather than invent coordinates.

The DRAFT shows selected accepted EVAL intervals. These scores cover every frame of 15 GT-backed clips from 3 held-out games (11,829 frames), split by game:

• Detection at IoU 0.5: 95.95% precision and 90.75% recall.
• Official TrackEval: HOTA 44.53, MOTA 88.45, IDF1 45.29.
• 824 ID switches; court calibration accepted 9.53% of main-view frames.

Court registration remains the main failure: none of 18 additional unscored EVAL clips received accepted calibration. Accepted estimates are approximate; independent court accuracy is unverified. These short clips are insufficient data for a real offensive playbook. The player model was trained on DEV games only. EVAL measured candidates for keep/reject decisions; it is not a separate untouched final test.

Next: independent court annotations, stronger occlusion handling, and longer multi-game possessions. The repository includes the baseline, rejected attempts, evaluation scripts, and failure evidence.

Code: https://github.com/mahin1-coder/PlaybookVision
Footage: SportsMOT (Cui et al., ICCV 2023), CC BY-NC 4.0.

#ComputerVision #SportsAnalytics #MultiObjectTracking #OpenSource
