I’m looking for computer vision and ML engineering opportunities. Here’s a project I’ve been building: PlaybookVision.

It takes basketball broadcasts and produces player tracks, anonymous jersey groups and estimated court coordinates. The video shows the actual model output: player boxes and IDs on the broadcast, with a 2D court panel where calibration is available.

I trained the player detector on DEV games and evaluated on 15 clips from 3 held-out games (11,829 frames):

• Detection: 95.95% precision, 90.75% recall at IoU 0.5.
• Tracking: HOTA 44.53, MOTA 88.45, IDF1 45.29.
• 824 ID switches; court calibration accepted 9.53% of main-view frames.

Court registration still needs work: no frames were accepted on 18 additional unscored EVAL clips. Selected working intervals in the demo don’t represent average coverage. Independent court accuracy and real-playbook recognition remain unverified. EVAL supported keep/reject decisions, rather than an untouched final test.

The repo includes a cached Python CLI, CPU support, tests, reproducible evaluation and rejected experiments. Next: stronger court calibration and identity continuity.

If your team is hiring for computer vision or ML engineering, I’d be glad to connect.

GitHub: https://github.com/mahin1-coder/PlaybookVision
Footage: SportsMOT (Cui et al., ICCV 2023), CC BY-NC 4.0.

#ComputerVision #MachineLearning #SportsAnalytics #OpenToWork
