# SportsMOT source checks — acquisition complete

The earlier login/source blocker is resolved. The official public repository was inspected first. It lacks the requested basketball list, so the explicitly authorized visual fallback was used. Hellfire98 supplied metadata and some previews but missing CDN objects returned HTTP 404; the previously authorized Lekim89 public mirror supplied the full basketball data without a login.

The source audit and all per-sequence sport decisions are preserved in `/Volumes/Untitled/playbookvision-data/sportsmot/source-discovery` and DECISIONS.md. Only basketball sequences were fully downloaded; other sports have classification previews only. No YouTube source was used.

Two complete hash passes agree: 67825 verified files, 80 basketball sequences, 67635 original frames, 80 MP4 conversions, 30 clips with public player GT, 18426929863 bytes. No hash mismatches. Manifest SHA-256: `c62ab205c914a190c31ea881180039bce979e5a6684c8ebba6836f29592cd50c`.

See INPUT.md for source revision, license, citation, dimensions, frame rate, duration and per-video SHA-256; SPLIT.md for the fixed game split. Dataset content, annotations and videos are excluded from Git. Earlier failures are retained in Git history and the external source-discovery logs.
