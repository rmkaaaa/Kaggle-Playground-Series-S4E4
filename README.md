# Abalone ring counts · S4E4

[Kaggle](https://www.kaggle.com/competitions/playground-series-s4e4/data)

How accurately can shell measurements predict ring counts? All scores are local. No Kaggle submission was made.

Насколько точно можно предсказать число колец по измерениям моллюска? Все оценки локальные. Прогнозы на Kaggle не отправлялись.

[Notebook / Ноутбук](study.ipynb) · [Scores / Оценки](trials.json)

## Holdout RMSLE · 0.152910

The fixed split uses 57,993 training, 14,499 validation and 18,123 holdout rows. The lowest validation error came from averaging three predictions in log space. Two histogram boosters use different feature sets. Extra Trees provides the third prediction. Shape and mass ratios alone slightly worsened the booster. For the 3,791 holdout examples with at least 12 rings, predictions fall short by 2.136 rings on average.

Для обучения выделено 57 993 строки, для выбора модели 14 499, для итоговой проверки 18 123. Минимальную ошибку на валидации дало усреднение в логарифмах двух моделей бустинга и Extra Trees. Геометрические признаки и доли массы по отдельности немного ухудшили результат бустинга. На 3 791 отложенном примере с 12 кольцами и более прогноз в среднем занижен на 2,136 кольца.

## Validation / Валидация

| Model / Модель | RMSLE ↓ |
| --- | ---: |
| median | 0.286152 |
| log_mean | 0.284704 |
| ridge | 0.160966 |
| log_ridge | 0.162110 |
| tree | 0.157024 |
| tree10 | 0.155059 |
| forest | 0.149239 |
| extra | 0.148705 |
| boost | 0.149241 |
| wide | 0.148540 |
| slow | 0.148277 |
| shape | 0.148586 |
| fractions | 0.148618 |
| blend | 0.147424 |

## Reproduce / Повторить

Place the three CSV files directly in `data/` and run from the project root using Python 3.12. Predictions stay in `output/submission.csv`.

Поместите три CSV непосредственно в `data/` и выполните команды из корня проекта с Python 3.12. Прогнозы сохраняются в `output/submission.csv`.

```bash
python -m pip install -r requirements.txt
python check_inputs.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python train.py
python check_submission.py
python -m unittest
diff trials.json output/trials.json
```

Git author and committer dates were reconstructed retrospectively to reflect a 2024 study schedule.
