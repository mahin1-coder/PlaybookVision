I built PlaybookVision and tested it on real basketball broadcast footage.

The idea is to turn broadcasts into useful tracking data: detect players, keep their identities across frames, group jerseys, and estimate positions on a 2D court. It runs locally on MP4/MOV files and caches each stage.

I split SportsMOT by game, then trained the player detector on DEV games only. On 15 scored EVAL clips from 3 held-out games (11,829 frames):

• Detection: 95.95% precision and 90.75% recall at IoU 0.5.
• Tracking: HOTA 44.53, MOTA 88.45, IDF1 45.29.
• 824 ID switches; court calibration accepted 9.53% of main-view frames.

Court registration is still the biggest problem. It accepted no frames on 18 additional unscored EVAL clips, and independent court accuracy is unverified. The short clips did not produce a verified playbook. EVAL was used for keep/reject decisions, so these are validation results, not a separate untouched final test.

Next: independent court labels, better identity continuity, and longer possessions.

The video shows the model’s tracking output and court projections where calibration is available. The code, benchmark results and failure report are here:
https://github.com/mahin1-coder/PlaybookVision

Footage: SportsMOT (Cui et al., ICCV 2023), CC BY-NC 4.0.

#ComputerVision #SportsAnalytics #MultiObjectTracking #OpenSource

If your team is hiring, I’d be glad to connect.
