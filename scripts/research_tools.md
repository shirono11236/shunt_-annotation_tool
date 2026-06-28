# Research Tools

このファイルは、アノテーションツール本体を作る前に使用した調査用スクリプトのメモです。
アプリ本体は `shunt_annotator/` パッケージにあります。

## 音声データ監査スクリプト

wavデータ全体の統計、周波数成分、スペクトログラム化の候補設定を確認するためのスクリプトです。

```bash
python scripts/audio_data_audit.py --wav_dir ./data --out_dir ./outputs/data_audit
```

BCSセンサだけを分析する場合:

```bash
python scripts/audio_data_audit.py --wav_dir ./data --out_dir ./outputs/data_audit --channel_index 0
```

少数ファイルで動作確認する場合:

```bash
python scripts/audio_data_audit.py --wav_dir ./data --out_dir ./outputs/data_audit_test --channel_index 0 --max_files 10
```

主な出力:

- `file_summary.csv`: wavファイルの基本情報
- `amplitude_summary.csv`: 振幅、RMS、dBFS、クリッピング率、無音率
- `frequency_summary.csv`: Welch法による周波数成分、f90/f95/f99、帯域別エネルギー比
- `db_distribution_summary.csv`: STFT後のdB値分布
- `beat_interval_summary.csv`: RMS包絡による拍動間隔の概算
- `audit_report.md`: 自動生成レポート
- `recommendations.json`: 初期値検討用の候補

## 代表wav比較ビューア

1つのwavから複数条件のスペクトログラムをグリッド保存して、目視比較するためのスクリプトです。

```bash
python scripts/spectrogram_comparison_viewer.py \
  --wav_path "./data/BCS10_8001/100_2020-2-3_7-41-57　BCS10　8001　吻合部２.wav" \
  --out_dir ./outputs/comparison_viewer \
  --peak_time_sec 2.0
```

条件を絞る例:

```bash
python scripts/spectrogram_comparison_viewer.py \
  --wav_path "./data/BCS10_8001/100_2020-2-3_7-41-57　BCS10　8001　吻合部２.wav" \
  --out_dir ./outputs/comparison_viewer_ch0 \
  --peak_time_sec 2.0 \
  --channel_index 0 \
  --spectrogram_type stft \
  --n_fft 1024 \
  --f_max 2000 4000 \
  --window_sec 1.2 1.6
```

## Notes

- 元wavファイルは読み込みのみで変更しません。
- `outputs/` はGit管理対象外です。
- WSLで `python` コマンドがない場合は `python3` を使ってください。
