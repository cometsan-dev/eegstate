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

## 5. 額の動作の録音 (どの動作が見分けやすいか集める)

キーと「想像」の方向は、Muse ではほぼ当たらなかった (2 回・200 試行、2026-11-15/16)。
代わりに、額の電極 (AF7/AF8) にはっきり出る顔・目の動作を合図つきで録って、見分けやすいものを集める。
これは眼電・筋電で、脳波ではない。

`tools\win_actions_wai.bat` をダブルクリック (録音 → 解析まで続けてやる)。手で動かすなら:
```powershell
python tools/action_cues.py --person wai                       # 11 動作 × 12 回 (約 12 分)
python tools/action_analyze.py data/act_<日時>_wai            # → logs/act_<日時>_wai/analysis.txt と waveforms.png
```
- 始める前の確認 (窓の中で順に出る):
  1. **音**: 「音が聞こえたらスペース」の声とピッが鳴る。聞こえなければ r でもう一度。画面に出力先の名前と音量が出るので、
     「Steam Streaming Speakers」など本体のスピーカーでないときは、タスクバーのスピーカーのアイコンで出力先を変える
     (2026-12-06 はこれが原因で声が出ていなかった)
  2. **Muse**: 受信の速さと 4ch の接触 (○ / △ / ✕) が出る。✕ やデータが届いていない間は進めない。休憩ごとにも同じ確認が出る
- 各合図の直前 2 秒の接触が記録に残り、額 (AF7/AF8) が ✕ だった試行は解析で外す
- 動作: 休み / 視線 左・右・上・下 (目だけ動かして ＋ に戻す) / まばたき / 左ウインク / 右ウインク / 舌 左・右 (口を閉じたまま舌先で頬の内側を押す) / 目を閉じる (ピッまで)
- 眉上げ・眉ひそめは外した (2026-12-06)。額が動いてバンドと電極がずれるおそれがある
- 頭は動かさない、噛みしめない。まばたきは「・」の休憩中に
- 動作を絞るなら `--only "視線 左,視線 右,舌 左,休み"`
- `analysis.txt` の 3 番 (組み合わせ) で「いちばん苦手」が 90% 以上のところまでが、操作に使える候補

## 6. 使えそうな動作をリアルタイムで確かめる

`tools\win_live_wai.bat` をダブルクリック (Muse をつないだあと)。手で動かすなら:
```powershell
python tools/live_check.py --person wai
```
- 8 つのパネルが、検出したときに黄色く光る: 視線 左・右 / 左ウインク・右ウインク (額の眼電、`tools/face_inputs.py`) /
  首振り 左・右 (ジャイロ) / 噛みしめ・2回まばたき (マイクラと同じ `tools/mc_inputs.py`)
- 起動したら 2 秒頭を止め、そのあと 8 秒噛みしめない (基準を取る。「準備ができました」と声が出る)
- **t** でテスト: 声の合図で 8 動作 + 休み を各 5 回 (約 5 分)。終わると「取れた回数」と「ほかに出たもの」の表が出て、
  `logs/live_<日時>_wai/` に残る
- 視線・ウインクの決まりは 2026-12-06 のワイ君の録音から決めた (録音を流すと 5 つで 93%)。右ウインクが「2回まばたき」にも
  数えられることがある (録音では 12 回中 4 回) ので、テストの「ほかに出たもの」を見る
- ウインク・強いまばたきのあと 1 秒は視線を数えない (2026-12-06。閉じて開けたあとの尾が視線に化けていた)
- 開いている間の生の信号を `data/live_<日時>_wai_eeg.csv` / `_imu.csv` に残す (取れなかった動作の原因を調べるため)。
  残さないなら `--no-raw`
- どれも眼電・筋電・頭の動きで、脳波ではない
