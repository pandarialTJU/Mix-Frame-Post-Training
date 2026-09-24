# Dataset manifests

For labeled train/dev files, labels are required. For evaluation files where labels are hidden, keep the label column but leave each label cell empty; the scoring program will write scores and skip local EER calculation.

The scripts read UTF-8 CSV files with these required columns:

```csv
utterance_id,path,label
LA_T_1000137,ASVspoof2019_LA_train/flac/LA_T_1000137.flac,bonafide
LA_T_1000138,ASVspoof2019_LA_train/flac/LA_T_1000138.flac,spoof
```

`path` may be absolute or relative to the manifest directory (or to `--audio-root`). Labels are `bonafide`/`1` and `spoof`/`0`. Use separate, official train and development manifests for each stage. Do not place evaluation examples in a training or validation manifest.

This directory intentionally contains no audio, trial lists, or dataset metadata. ASVspoof data must be obtained from its official organizers and used under their terms.
