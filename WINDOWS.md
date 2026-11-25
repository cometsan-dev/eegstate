# Windows で動かす (ワイ君向け)

Mac 用の手順 (HANDOFF.md・PRESETS.md の `tools/term.sh` など) は Mac のときだけ使う。Windows ではこのページの手順で動かす。
コードは同じで、Windows のときだけ `tools/win_compat.py` に切り替わる (Mac の処理は消していない)。

| Mac | Windows (自動で切り替わる) |
|---|---|
| `mouse_delta.py` (CGEvent でマウスの移動量・キー・クリック) | `win_compat.py` の `MouseDelta` (SendInput) |
| 前面のアプリ (`lsappinfo`)・ゲームフォルダの判定 (`ps`) | 前面の窓 (`GetForegroundWindow`)・`psutil` で javaw.exe の `--gameDir` |
| `say -v Kyoko` / `afplay` | Windows の音声合成 (日本語の声) / `winsound` |
| App Nap を止める | Windows 11 の電力調整 (EcoQoS) を止める・タイマー 1 ms |
| `tools/term.sh` で Terminal.app から muselsl | 不要。PowerShell からそのまま `muselsl stream` |
| アクセシビリティの許可 | 不要 (ただしマイクラを管理者で動かさない) |

**Windows の実機ではまだ試していない (2026-11-11)。** うまく動かないところがあったら、出たメッセージをそのまま見せてください。

## 1. セットアップ (最初の 1 回)

PowerShell で、このフォルダ (`eegstate-main`) に入って:

```powershell
py -3.12 -m venv .venv          # Python 3.10〜3.12
.venv\Scripts\activate
pip install -r requirements.txt  # Windows では psutil も入る
pip install muselsl
```

確認:
```powershell
python tests/test_headless.py -q                 # → OK seed 0
python tools/win_compat.py --say "テストです"      # 日本語の声が出るか
```
声が出ないときは、Windows の設定 → 時刻と言語 → 音声 で「日本語」の音声を追加する。

## 2. マイクラの準備 (最初の 1 回)

1. ランチャーで新しい起動構成を作る。名前は「Noha 脳波操作 1.20.4」、バージョン 1.20.4、
   **ゲームディレクトリは `C:\Users\itigo\minecraft`** (このフォルダの隣)。ほかの起動構成には触らない。
2. ゲームの設定: マウス感度 100% (既定)、**Raw Input: オン**、表示は **ウィンドウ** か **ボーダーレス** (全画面だと正面の目印が見えない)。
3. **マイクラを「管理者として実行」しない** (管理者のアプリには、普通の権限から入力を送れない)。

ほかのフォルダのマイクラで試すだけなら、`--game-dir ""` を付けると「窓の名前が Minecraft の java」なら送る。

## 3. 毎回の手順

1. **Muse を着ける** (PRESETS.md §2 の 1 と同じ)。スマホの Muse アプリは閉じる。
2. **つなぐ** (PowerShell の窓をもう 1 つ開いて、そのまま置いておく):
   ```powershell
   .venv\Scripts\activate
   muselsl list                                   # Muse-XXXX と アドレス (00:55:DA:...) が出る
   muselsl stream --address <出たアドレス> --retries 3 --acc --gyro
   ```
   BlueMuse で Start streaming しても使える (ストリームの名前・種類の違いは自動で吸収する)。
3. **接触を見る** (4 つとも ○ になるまで着け直す):
   ```powershell
   python tools/contact_meter.py --seconds 120
   ```
4. **マイクラ操作を開く** (ワイ君のプリセット):
   ```powershell
   python tools/gyro_look.py --send --preset wai --no-dir --calib-focus-after 25
   ```
   - `--no-dir`: 方向の学習機は今 sato の録音で学習しているので、ワイ君では使わない (PRESETS.md §4)
   - `--calib-focus-after 25`: 25 秒後に集中ゲージの較正 (20 秒ぼんやり → 20 秒暗算)。1 回やれば `wai.json` に残るので、次からは外す
   - 開いてから **2 秒頭を止める**、そのあと **8 秒噛みしめない**
5. マイクラをクリックしてゲームに戻る。止めるときは Alt+Tab でマイクラ以外を前面にするか、ジャイロ視点の窓で `q`。

### 送れているか分からないとき
```powershell
python tools/win_compat.py --front        # 前面の窓が「送ってよい」と判定されるか (マイクラを前面にして見る)
python tools/win_compat.py --test-spin    # ワールドに入ると 右 90° → 戻る → 下 30° → 戻る
```
`--front` で `(False, ...)` のままなら、ゲームディレクトリが `C:\Users\itigo\minecraft` になっていないか、
マイクラが管理者で動いている。

## 4. 方向の録音 (ワイ君本人の学習機を作る)

PRESETS.md §4 と同じ。Windows でも声と「ピッ」が出る:
```powershell
python tools/direction_cues.py --person wai
python tools/direction_analyze.py data/dir_<日時>_wai
```

## 5. 遊びながら学習機を育てる

`tools\win_neuro.bat` (Muse は自動でつなぐ)。手順・ホットキー・正解率の読み方は [NEURO.md](NEURO.md)。
