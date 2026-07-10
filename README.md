# shunt_-annotation_tool

シャント音wavからRI/FV回帰用のスペクトログラム画像データセットを作成するためのアノテーションGUIです。

調査用スクリプトの使い方は [docs/research_tools.md](docs/research_tools.md) に分離しています。

## Setup

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / WSL / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

WSL/Ubuntuで `libGL.so.1` や `libxkbcommon.so.0` が無いというエラーが出る場合:

```bash
sudo apt-get update
sudo apt-get install -y libgl1 libegl1 libxkbcommon0 libxkbcommon-x11-0 libxcb-cursor0 libxcb-xinerama0 libxcb-keysyms1 libxcb-image0 libxcb-render-util0 libxcb-icccm4 libxcb-shape0
```

## Run

```bash
python app.py
```

または:

```bash
python -m shunt_annotator
```

## Basic Workflow

1. `Open wav folder` でwavフォルダを選択します。
2. 左の一覧からwavを選びます。
3. 下段のメイン表示を左クリックして拍動ピークを追加します。初期表示はスペクトログラムで、波形表示にも切り替えられます。
4. ピーク位置から `window_sec` 秒ぶんの512x512プレビューが上段に表示されます。
5. 右パネルで `channel_index`, `f_max`, `n_fft`, `vmin/vmax`, `window_sec` などを調整します。
6. `Save annotations` でアノテーションと生成設定を保存します。
7. `Export current file` または `Export all files` で画像を書き出します。

右クリックで近いピークを削除できます。ピークの縦線はドラッグして微調整できます。
選択中のピークは `←` / `→` キーでも微調整できます。

## Initial Settings

初期値は調査結果にもとづいて以下にしています。

```json
{
  "channel_index": 0,
  "spectrogram_type": "stft",
  "sample_rate": 44100,
  "n_fft": 1024,
  "hop_length": 256,
  "f_max": 6000,
  "vmin": -70,
  "vmax": 15,
  "window_sec": 0.8,
  "image_size": 512,
  "colormap": "turbo",
  "flip_frequency_axis": true
}
```

`channel_index=0` は1ch目のBCSセンサを使う想定です。
プレビューとカラー確認画像には既存カラーマップの `turbo` を使い、画像では低周波が下、高周波が上になる向きで表示します。
GUIでは `f_max` を2000Hzから8000Hzまで1000Hz刻みで選択できます。
ピーク画像は、wav全体をスペクトログラム化してから `peak_time_sec` を左端とする `window_sec` 分を切り抜いて生成します。

## Output

出力先は `output/` です。

```text
output/
├── annotations/
│   ├── annotations.csv
│   └── annotations.json
├── configs/
│   └── generation_config.json
├── images_gray/
├── images_color_preview/
├── arrays_npy/
└── logs/
    └── export_log.csv
```

`annotations.csv` には以下の列を保存します。

```csv
wav_file,wav_path,beat_index,peak_time_sec,start_time_sec,end_time_sec,valid,memo
```

ピーク時刻は画像上の座標ではなく、必ず秒単位で保存します。

## Reload Annotations

GUIの `Load annotations` から `output/annotations/annotations.csv` または `annotations.json` を選択します。

保存済みのピーク時刻を使い、右パネルで画像生成条件を変更して再書き出しできます。

## Batch Regeneration

GUIを使わずに、保存済みアノテーションと設定JSONから画像を再生成できます。

```bash
python -m shunt_annotator.export_cli \
  --annotations output/annotations/annotations.csv \
  --config output/configs/generation_config.json \
  --out_dir output
```

`generation_config.json` の `f_max`, `vmin`, `vmax`, `n_fft`, `window_sec`, `image_size`, `spectrogram_type` を変更すれば、同じピーク時刻から別条件の画像を作り直せます。

## Shortcuts

- `S`: アノテーション保存
- `N`: 次のwav
- `P`: 前のwav
- `Delete`: 選択ピーク削除
- `←` / `→`: 選択ピークを0.01秒ずつ移動
- `Shift+←` / `Shift+→`: 選択ピークを0.10秒ずつ移動
- `Ctrl+Z`: 直前に追加したピークを削除
- `A`: 自動ピーク検出
- `E`: 現在ファイルの画像を書き出し

## Notes

- 元wavファイルは変更しません。
- `data/`, `output/`, `outputs/` はGit管理対象外です。
- WSLでGUIを使う場合は、環境によって表示設定が必要になることがあります。
