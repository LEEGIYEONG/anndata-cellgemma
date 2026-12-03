# anndata-cellgemma

**Scanpy (`AnnData`) ↔ CellGemma 브릿지 & 커스텀 Stage 2 디코더 키트**

[![CI](https://github.com/<OWNER>/<REPO>/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

Google DeepMind의 단일세포 섭동(perturbation) 파운데이션 모델 [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b)을 **`Scanpy` / `scverse` (`AnnData`, `.h5ad`)** 연구 워크플로에 바로 연결하고, 자체 실험 데이터에 맞춰 **Stage 2 `ExpressionDecoder` MLP를 데이터 누수 없이 커스텀 캘리브레이션**할 수 있는 Python 패키지입니다.

---

## 왜 `anndata-cellgemma`인가? (공식 Studio와의 차별점)

Google의 공식 [CellGemma Perturbation Studio](https://huggingface.co/spaces/google/cellgemma)는 사전 정의된 벤치마크 샘플(`tahoe`, `k562`)에서 단일 질의를 시연하는 웹 스페이스입니다. 반면 현업 생물학자가 **내 연구실의 `.h5ad` 파일(환자 유래 오가노이드, 신규 암종 scRNA-seq)**을 CellGemma에 적용하려면 다음과 같은 진입장벽이 존재합니다.

1. **엄격한 전처리·프롬프트 규약:** z-score 스케일링 차단, 19,881개 HGNC protein-coding 심볼 매핑, pseudobulk `log1p` 정규화, `mean_delta_global` 기반 `Mean Global prediction` 생성, 비대화형 Gemma 4 턴 태그(`<bos><|turn>user\n...`) 준수
2. **Stage 1 잔차(`+GENE/-GENE`) vs 총 변화량(`LFC`) 구분:** Stage 1 출력은 무처리 대조군 대비 순수 DEG가 아니라 *데이터셋 평균 약물 반응(Mean-shift)*에서의 **잔차(Residual)**입니다. 이를 곧바로 경로 분석에 넣으면 생물학적 해석이 왜곡되므로, Stage 2 `ExpressionDecoder`로 복원한 총 LFC(`cellgemma_lfc`)를 분리해 사용해야 합니다.
3. **도메인 불일치(Assay Shift):** 기존 프리트레인 디코더(`tahoe`, `l1000`, `sciplex`, `norman` 등 13종)는 원천 데이터셋의 정규화 분포에 결합되어 있어, 신규 연구실 데이터에서는 소량 실험 데이터 기반 **Stage 2 MLP 재보정(`calibrate_decoder`)**이 필요합니다.

---

## 전체 아키텍처

```mermaid
flowchart LR
    A["Raw scRNA-seq (.h5ad)"] --> B["vocab & preprocess<br/>(HGNC 20K · Raw 가드 · Pseudobulk · log1p)"]
    B --> C["chemistry & prompt<br/>(Canonical SMILES · Tanimoto OOD · Gemma4 턴)"]
    C --> D{"Stage 1 추론 백엔드"}
    D -->|"Local GPU"| D1["HFTransformersBackend"]
    D -->|"Docker / Remote"| D2["VLLMBackend"]
    D -->|"No-GPU / CI"| D3["DryRunBackend"]
    D1 & D2 & D3 -->|"+GENE / -GENE 잔차"| E{"Stage 2 ExpressionDecoder"}
    E -->|"공식 13종"| E1["Pretrained safetensors"]
    E -->|"신규 데이터셋"| E2["calibrate_decoder() (Perturbation CV)"]
    E1 & E2 --> F["AnnData 출력<br/>(cellgemma_lfc · residual_rank · decoupleR/Scanpy)"]
```

---

## 주요 기능

* **HGNC 어휘 정렬 및 Raw-Count 가드레일 (`vocab`, `preprocess`)**
  * `spaces/google/cellgemma` 기반 **19,881개 인간 protein-coding HGNC 심볼** 카탈로그 내장
  * Ensembl ID(`ENSG...` 버전 접미사 제거 포함) 정규화, 음수/z-score 행렬 자동 차단, 그룹별·부트스트랩 리샘플링 pseudobulk(`n_bootstrap`) 지원
* **화학 구조 검증 및 엄격한 프롬프트 계약 (`chemistry`, `prompt`)**
  * RDKit Canonical Isomeric SMILES 변환 및 Morgan Fingerprint **Tanimoto 유사도 기반 OOD(Out-of-Distribution) 경고**
  * Drug / CRISPR(`kg_sentences.json`) / Cytokine / Clinical / Combinatorial 공식 포맷 완벽 준수
* **플러그형 Stage 1 추론 백엔드 (`backends`)**
  * `HFTransformersBackend`: Left-padding 배치 생성, `add_special_tokens=False`, `[eos, <turn|>]` 이중 종료 토큰, 토큰 길이 기반 truncation(`is_truncated`) 정밀 감지
  * `VLLMBackend`: OpenAI 호환 `/v1/completions` 비동기 동시 요청 클라이언트 (Windows **Docker Desktop GPU** 및 원격 서버 연동 최적화)
  * `DryRunBackend`: GPU 없이 프롬프트 계약 검증 및 결정론적 리플레이 실행
* **Stage 2 `ExpressionDecoder` & 커스텀 캘리브레이션 (`decoder`, `calibrate`)**
  * 공식 `google/cellgemma-e4b/decoders/<dataset>/` 13종(12-dim feature + baseline, `12,100` bytes `safetensors`)과 100% 호환되는 `ExpressionDecoder`
  * **`calibrate_decoder()`**: 세포 랜덤 분할이 아닌 **Perturbation(`condition_col`) 단위 K-Fold 교차검증**과 폴드 내부 독립 `mean_delta_global` 추정을 통해 데이터 누수 없이 **Mean-Shift Baseline 대비 Pearson $\Delta$ 개선**을 검증한 뒤 3-파일 공식 포맷으로 내보내기(`save_decoder_to_dir`)
* **`scverse` / `decoupleR` 다운스트림 연동 (`downstream`)**
  * Stage 2 총 변화량(`cellgemma_lfc`) 기반 경로/TF 활성 스코어링(`score_pathways`, `decoupleR` 또는 내장 ULM/WMean + `.gmt` 로더)
  * `decompose_mean_vs_residual()`: 유전자별 `total_lfc = mean_shift + residual` 정량 분해
  * `embed_predictions()`: `Scanpy` PCA/UMAP(미설치 시 NumPy SVD PCA 폴백)

---

## 설치 방법

```bash
git clone https://github.com/<OWNER>/<REPO>.git
cd <REPO>
python -m venv .venv
# Windows: .\.venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -e .
# 선택 의존성:
pip install -e ".[transformers]"   # 로컬 Gemma 4 Transformers 추론
pip install -e ".[downstream]"     # Scanpy & decoupleR 연동
pip install -e ".[dev]"            # pytest & ruff
```

---

## 빠른 시작 (Zero-GPU Quickstart)

실제 `google/cellgemma-e4b`의 `tahoe` 대조군 단일세포 픽스처(`10 × 19,720`)와 공식 Stage 2 디코더를 사용하는 예제를 GPU 없이 바로 실행할 수 있습니다:

```bash
python examples/quickstart_dryrun.py
```

```python
import anndata as ad
from anndata_cellgemma import (
    DryRunBackend,
    PerturbationSpec,
    decompose_mean_vs_residual,
    load_decoder_from_dir,
    predict_anndata,
    prepare_anndata,
    score_pathways,
)

# 1. .h5ad 로드 및 CellGemma 규격 정렬
adata = ad.read_h5ad("tests/fixtures/tahoe_controls_10cells.h5ad")
decoder, mean_deltas, dec_genes = load_decoder_from_dir("tests/fixtures/decoders/tahoe")

states = prepare_anndata(
    adata,
    groupby="dataset",
    mean_deltas=mean_deltas,
    decoder_genes=dec_genes,
    n_bootstrap=3,
    already_normalized_log1p=True,
)

# 2. 추론 실행 ("vllm://localhost:8000" 또는 HFTransformersBackend로 교체 가능)
perts = [
    PerturbationSpec(
        kind="drug",
        name="Panobinostat",
        smiles="Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
        concentration_um=0.5,
    )
]
backend = DryRunBackend(
    replay_map={("tahoe", "Panobinostat"): "+H1-0 +H3-3B +CALR +CDKN1A +GADD45A -MDM2 -MYC"}
)
pred = predict_anndata(states, perts, decoder, backend)

# 3. 총 LFC 기반 경로 분석 및 Mean-shift vs Residual 분해
score_pathways(
    pred,
    {"HDAC_Chromatin_Immune": ["H1-0", "H3-3B", "CALR", "CDKN1A", "GADD45A"]},
    layer="cellgemma_lfc",
    method="ulm",
)
print(decompose_mean_vs_residual(pred, obs_id="tahoe__Panobinostat", n_top=8))
```

---

## 커스텀 Stage 2 디코더 캘리브레이션 (`calibrate_decoder`)

```python
from anndata_cellgemma import calibrate_decoder, save_decoder_to_dir

result = calibrate_decoder(
    obs_adata,
    condition_col="perturbation",
    control_label="DMSO",
    groupby="cell_type",
    backend="vllm://localhost:8000",
    n_folds=3,
)
print(result.report)
save_decoder_to_dir(result.decoder, result.mean_deltas, "my_lab_decoder/")
```

---

## Docker Desktop을 이용한 `vLLM` Stage 1 서빙

Windows 환경에서는 `vLLM`을 **Docker Desktop** Linux 컨테이너(`--gpus all`)로 구동하고 `VLLMBackend`로 연결하는 방식을 권장합니다.

> **VRAM 참고:** `google/cellgemma-e4b`의 비양자화 `bfloat16` 가중치(3개 샤드)는 약 15.5 GB입니다. 6 GB급 노트북 GPU(예: RTX 3060 Laptop GPU)에서는 비양자화 단독 적재가 어렵므로 양자화, `accelerate` CPU 오프로드(`device_map="auto"`), 또는 16 GB 이상 VRAM의 워크스테이션/원격 GPU 서버 사용을 권장합니다.

```powershell
docker run --rm --gpus all `
  -p 8000:8000 `
  -v "$env:USERPROFILE\.cache\huggingface:/root/.cache/huggingface" `
  -e HF_TOKEN=$env:HF_TOKEN `
  vllm/vllm-openai:latest `
  --model google/cellgemma-e4b `
  --max-model-len 16384
```

```python
from anndata_cellgemma import VLLMBackend, predict_anndata

backend = VLLMBackend("http://localhost:8000", max_concurrency=4)
backend.health_check()
pred = predict_anndata(states, perts, decoder, backend=backend)
```

---

## 출력 `AnnData` 스키마

| 저장 위치 | 내용 |
| :--- | :--- |
| `pred.X` / `.layers["cellgemma_pred"]` | Stage 2 복원 최종 예측 발현량 (`log1p` 공간) |
| `.layers["cellgemma_lfc"]` | 무처리 대조군 대비 총 예측 LFC (`pred - ctrl`) |
| `.layers["cellgemma_lfc_std"]` | 부트스트랩 리샘플 간 LFC 표준편차 (`n_bootstrap > 1`) |
| `.layers["cellgemma_residual_rank"]` | Stage 1 순수 잔차 부호·순위 점수 (`+1/(r+1)` / `-1/(r+1)`) |
| `.layers["cellgemma_ctrl"]`, `.layers["cellgemma_baseline"]` | 정렬된 대조군 발현량 및 Mean-shift 기준선 |
| `.obsm["pathway_<method>_score"]`, `_pval` | `decoupleR` 또는 내장 ULM/WMean 경로 활성 점수 및 p-value |
| `.uns["cellgemma_meta"]` | 백엔드, 어휘 매핑 커버리지, Tanimoto OOD 판정, 연구 면책 정보 |

---

## 테스트 실행

```bash
pytest -v
```

---

## 출처 및 연구 면책 조항

* 본 프로젝트는 Google DeepMind의 [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b)(Apache 2.0) 및 [`spaces/google/cellgemma`](https://huggingface.co/spaces/google/cellgemma)(Apache 2.0) 인터페이스를 기반으로 구현되었으며, `tests/fixtures/` 내 샘플 데이터 역시 해당 Apache 2.0 저장소에서 추출되었습니다.
* **연구 전용(Research Use Only):** CellGemma의 예측은 *in vitro* 전사체 패턴에 기반한 탐색적 가설 생성용(~48.9% 벤치마크 신호 설명력)이며, 임상 진단·치료 결정에 사용할 수 없고 반드시 독립적인 실험실(wet-lab) 검증이 필요합니다.
