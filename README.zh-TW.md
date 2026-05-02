# Poison Tester UI（繁體中文）

Poison Tester UI 是一套用於資料投毒與後門研究的互動式實驗工具。它提供從攻擊建立、受污染模型重訓、防禦篩選，到可重現執行結果匯出的完整流程，涵蓋 TensorFlow/Keras、PyTorch 與表格型 SVM 場景。

English version: see [README.md](README.md).

## 這個專案能做什麼

- 透過單一介面執行從攻擊到防禦的完整實驗流程
- 支援影像與表格資料的投毒工作流程
- 產出報告、圖表、執行中繼資料與可下載的封存檔
- 同時提供 Gradio 介面與基於 FastAPI 加 HTML 的瀏覽器介面
- 將攻擊、防禦、報告與視覺化邏輯維持在同一個程式碼庫中

## 可用介面

### Gradio 介面

Gradio 應用程式由 [app.py](app.py) 啟動。這是原始的互動式介面，且目前仍是主要的工作流程後端。

### FastAPI 加 HTML 介面

瀏覽器介面由 [fastapi_server.py](fastapi_server.py) 提供，前端頁面使用 [index_Poison.html](index_Poison.html)。它直接重用 [app.py](app.py) 的工作流程邏輯，而不是另外複製攻擊或防禦實作。

## 支援的工作流程

### TensorFlow/Keras 影像流程

典型流程：

1. 載入 NPZ 影像資料集
2. 載入已編譯的 Keras 模型（.h5），並包裝成 ART KerasClassifier
3. 執行投毒或後門攻擊
4. 重訓受攻擊模型
5. 套用所選防禦
6. 在啟用篩選型防禦時，使用保留下來的樣本再次重訓
7. 匯出報告、圖表、artifact 與執行封存檔

支援的攻擊：

- Hidden Trigger Backdoor（ART）
- Clean-label Backdoor（ART）
- Backdoor Poisoning（ART）

支援的防禦：

- Spectral Signature
- Activation Defence
- Neural Cleanse mitigation

### PyTorch 影像流程

典型流程：

1. 載入 NPZ 影像資料集
2. 載入 PyTorch 模型（.pt），並驗證它可被包裝為 ART PyTorchClassifier
3. 執行投毒攻擊
4. 重訓受攻擊模型
5. 套用所選防禦
6. 匯出 artifact、圖表與報告

支援的攻擊：

- Feature Collision（ART, PyTorch）
- Backdoor Poisoning（ART, PyTorch）
- Gradient Matching（clean-label targeted poisoning, PyTorch）
- Sleeper Agent（ART, PyTorch）

支援的防禦：

- Spectral Signature
- Activation Defence

### SVM 表格流程

此流程支援在二元表格資料上，結合 sklearn SVC 與 ART 的 SVM poisoning 邏輯進行投毒實驗。

## 主要特性

- 在執行觸發式攻擊前提供 trigger 預覽
- 每次執行都會保存 poisoned sample gallery
- 為長時間工作提供分階段進度更新與中斷控制
- 保存攻擊中繼資料、防禦中繼資料、篩選摘要與模型封裝結果
- 最終圖表涵蓋 metric bar、ROC、重訓 loss 與防禦效果

## 專案結構

- [app.py](app.py)：Gradio 入口與核心工作流程協調
- [fastapi_server.py](fastapi_server.py)：瀏覽器介面的 FastAPI 後端
- [index_Poison.html](index_Poison.html)：瀏覽器前端
- [poison_tester_ui](poison_tester_ui)：攻擊、防禦、資料工具、繪圖、報告與模型載入的核心套件
- [sample_generator](sample_generator)：範例資料集與模型產生腳本
- [assets](assets)：可重用或已產生的範例資產
- [run](run)：每次執行的輸出資料夾與封存檔

## 輸入格式

### 影像資料集

影像流程預期輸入為 NPZ。

支援的 schema：

- Schema A: x_train, y_train, x_val, y_val, x_test, y_test
- Schema B: x, y, train_idx, val_idx, test_idx

說明：

- x 可以是 NHWC 或 NCHW
- y 可以是形狀為（N,）的整數標籤，也可以是形狀為（N, K）的 one-hot 標籤

### 表格資料集

表格流程接受 CSV 或 NPZ 輸入。

說明：

- CSV 的 label 欄位由介面中指定
- 驗證集與測試集切分比例可在介面中調整

### 模型輸入

- TensorFlow/Keras 流程：已編譯的 .h5 模型
- PyTorch 流程：由 [app.py](app.py) 驗證路徑支援的 .pt 模型封裝
- 表格流程：從 .joblib 或 .pkl 載入的 sklearn SVC，或直接使用目前資料集訓練

## 安裝

請使用 Python 3.10 或更新版本。

1. 建立並啟用虛擬環境
2. 安裝相依套件

   pip install -r requirement.txt

注意：此儲存庫中的相依檔名是 [requirement.txt](requirement.txt)。

## 快速開始

### 啟動 Gradio 介面

在專案根目錄執行：

python app.py

接著開啟終端顯示的 Gradio 網址。

### 啟動 FastAPI 加 HTML 介面

在專案根目錄執行：

uvicorn fastapi_server:api --host 127.0.0.1 --port 8000

接著在瀏覽器開啟 http://127.0.0.1:8000。

FastAPI 伺服器會在根路由提供 [index_Poison.html](index_Poison.html)，並額外公開瀏覽器介面所需的工作流程與預覽端點。

## 產生的輸出

每次執行都會在 [run](run) 下建立一個帶時間戳記的資料夾。

常見輸出包含：

- 環境與執行中繼資料
- 攻擊 artifact，例如 poisoned indices 與攻擊設定
- 防禦 artifact，例如保留或剔除的索引與防禦專屬輸出
- 指標、ROC、重訓 loss、拒絕行為與防禦效果的圖表
- Markdown 與 JSON 報告
- 可下載的 run zip 封存檔

依工作流程不同，輸出也可能包含封裝後的 defended model 與已保存的 poisoned sample 預覽。

## 範例資料與固定資產生成

範例產生器位於 [sample_generator](sample_generator)。

例如，要建立 toy 二元表格資料集與對應的 SVC fixture，可以執行：

python sample_generator/generate_svm_poison_fixture.py

這會在 [assets/tabular](assets/tabular) 下寫出範例檔案，包含：

- CSV 資料集
- 已訓練的 sklearn.svm.SVC 模型
- JSON 格式的產生中繼資料

## 注意事項與限制

- 高迭代攻擊可能需要很長的執行時間
- 攻擊成功率可能對前處理選擇、feature layer 選擇與訓練初始化非常敏感
- 某些防禦結果會強烈受到實際 poison fraction 與所選 reject-rate target 的影響
- PyTorch 支援度取決於模型封裝是否與目前的 ART 包裝路徑相容
- 瀏覽器介面與 Gradio 介面共用同一套後端邏輯，因此兩者的工作流程行為應維持一致