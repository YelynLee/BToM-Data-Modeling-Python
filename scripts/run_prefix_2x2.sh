#!/usr/bin/env bash
# Prefix-step 2x2 (계열 x 성능) 분석 전체 재현.
# 저장소 루트에서 실행:  bash scripts/run_prefix_2x2.sh
# 필요한 데이터 (CSV는 git에 없음 -> 직접 배치):
#   results/claude-opus-4-6/vanilla/prefixstep/thinking_off/subject_01..05.csv
#   results/claude-sonnet-4-6/vanilla/prefixstep/thinking_off/subject_01..05.csv
#   results/gemini-2.5-pro/vanilla/prefixstep/subject_01..05.csv
#   results/gemini-2.5-flash/vanilla/prefixstep/subject_01..05.csv
#   End-step: results/<model>/vanilla/model_data.pkl (phase 그림의 End-step 점, final_step_compare)
set -euo pipefail
OUT=results/stats/prefix_2x2
NBOOT=${NBOOT:-2000}
mkdir -p "$OUT"

OPUS=results/claude-opus-4-6/vanilla/prefixstep
SONNET=results/claude-sonnet-4-6/vanilla/prefixstep
PRO=results/gemini-2.5-pro/vanilla/prefixstep
FLASH=results/gemini-2.5-flash/vanilla/prefixstep
RUNS=("Opus|Claude|better|$OPUS" "Sonnet|Claude|worse|$SONNET" "Gemini-Pro|Gemini|better|$PRO" "Gemini-Flash|Gemini|worse|$FLASH")

echo "== 1. Fig 5b: Check-GoBack (Present) 궤적 + 분기점"
python analysis/plot_group_2x2.py --group 1 --n_boot "$NBOOT" --runs "${RUNS[@]}" \
    --out "$OUT/group1_trajectory_2x2.png"

echo "== 2. Fig 6a (최종 판단, 증거 민감도, baseline), Fig 6b (시나리오 수준 VPA), 대비"
python analysis/prefix_2x2.py --n_boot "$NBOOT" --runs "${RUNS[@]}" --out_dir "$OUT"

echo "== 3. 증거 민감도 5분위 곡선 (전체 / 그룹 1 제외 검증; 요약값은 2단계 metrics CSV)"
python analysis/evidence_sensitivity.py --n_boot "$NBOOT" --runs "${RUNS[@]}" --out_dir "$OUT"
python analysis/evidence_sensitivity.py --n_boot "$NBOOT" --runs "${RUNS[@]}" --out_dir "$OUT" \
    --groups 2,3,4,5,6,7 --tag _excl_group1

echo "== 4. (참고) 구간별 증거 스텝 반응 (early / late) — 증거 민감도로 대체됨"
python analysis/evidence_response.py --n_boot 1000 --runs "${RUNS[@]}" --out_dir "$OUT"

echo "== 5. 5개 그룹 phase 개관 (belief / desire, 원점수 / LLM − BToM)"
LABELS=("Claude-4.6-Opus" "Claude-4.6-Sonnet" "Gemini-2.5-Pro" "Gemini-2.5-Flash")
for SC in desire belief; do
  python analysis/plot_stepwise_phase.py --score "$SC" --input "$OPUS" "$SONNET" "$PRO" "$FLASH" \
      --labels "${LABELS[@]}" --better Claude-4.6-Opus Gemini-2.5-Pro \
      --title "Prefix-step $SC by phase (2x2: family x capability)" --out "$OUT/phase_${SC}.png"
  python analysis/plot_stepwise_phase.py --score "$SC" --delta --input "$OPUS" "$SONNET" "$PRO" "$FLASH" \
      --labels "${LABELS[@]}" --better Claude-4.6-Opus Gemini-2.5-Pro \
      --title "Prefix-step $SC by phase, LLM − BToM (2x2: family x capability)" --out "$OUT/phase_${SC}_delta.png"
done

echo "== 6. 교차 확인: 마지막 스텝 vs End-step, 토큰"
python analysis/final_step_compare.py --model claude-opus-4-6   --input "$OPUS/thinking_off"   --labels Prefix-step --out "$OUT/final_step_claude-opus-4-6.csv"
python analysis/final_step_compare.py --model claude-sonnet-4-6 --input "$SONNET/thinking_off" --labels Prefix-step --out "$OUT/final_step_claude-sonnet-4-6.csv"
python analysis/final_step_compare.py --model gemini-2.5-pro    --input "$PRO"   --labels Prefix-step --out "$OUT/final_step_gemini-2.5-pro.csv"
python analysis/final_step_compare.py --model gemini-2.5-flash  --input "$FLASH" --labels Prefix-step --out "$OUT/final_step_gemini-2.5-flash.csv"
python analysis/token_summary.py --input "$OPUS/thinking_off" "$SONNET/thinking_off" "$PRO" "$FLASH" \
    --labels Opus Sonnet Gemini-Pro Gemini-Flash --out "$OUT/tokens.csv"

echo "== 7. End-step VPA, 같은 2x2 형식 (results/stats/vpa/)"
python analysis/endstep_vpa_analysis.py --family_2x2 --n_boot "$NBOOT"

echo "== 8. End-step VPA, 원래 그림 (Worse 6개 = Fig 4b, Better 4개 = Fig S3; 같은 서식) (results/stats/vpa/)"
python analysis/endstep_vpa_analysis.py --n_boot "$NBOOT"

echo "== 9. End-step 사람과의 상관 forest (Supp. Fig. S1 개선판; results/)"
python analysis/plot_endstep_forest.py --grouped --no_rmse --n_boot "$NBOOT"                   # _grouped_alt.png
python analysis/plot_endstep_forest.py --grouped --no_rmse --highlight anthropic,gemini --n_boot "$NBOOT"   # _grouped_alt_highlight.png
python analysis/plot_endstep_forest.py --grouped --no_rmse --bold_all --n_boot "$NBOOT"          # _grouped_alt_bold.png (논문 Fig S1)
python analysis/plot_endstep_forest.py --grouped --no_alt --no_rmse --n_boot "$NBOOT"          # _grouped.png
git checkout -- results/S5_figS1_vanilla_with_partial.png 2>/dev/null || true                  # 기존 원본 그림은 유지

echo "== 10. 부록 표: VPA total adj. R² + 전체 모형 β [95% CI] (Prefix-step 3변형, End-step 10모델)"
python analysis/vpa_tables.py     # -> $OUT/prefix_2x2_vpa_table.csv, results/stats/vpa/vpa_endstep_vanilla_table.csv

echo "done -> $OUT, results/stats/vpa, results/"
