from pathlib import Path
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_log_error
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor, ExtraTreesRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

out = Path('output')
out.mkdir(exist_ok=True)
# %% Load competition tables | Загрузка таблиц
train, test, template = [pd.read_csv(f'data/{f}.csv') for f in ('train','test','sample_submission')]
print(train.shape, test.shape, template.shape)
# %% Verify keys and columns | Проверка ключей и столбцов
assert test.id.equals(template.id) and train.id.is_unique and test.id.is_unique
assert not train.id.isin(test.id).any()
assert train.drop(columns='Rings').columns.equals(test.columns)
assert list(template) == ['id', 'Rings']
print('IDs OK')
# %% Inspect missing values and duplicates | Пропуски и повторы
for frame in (train, test):
    print('missing', frame.isna().sum().sum(), 'duplicate features', frame[test.columns[1:]].duplicated().sum())
    assert not frame.isna().any().any()
# %% Reserve independent test rows | Отложенная выборка
dev, hold = train_test_split(train.index, test_size=.2, random_state=404)
fit, val = train_test_split(dev, test_size=.2, random_state=44)
assert not set(dev).intersection(hold)
print(len(fit),len(val),len(hold))
# %% Inspect training ranges | Диапазоны обучающих данных
y = train.Rings
print(train.loc[fit].drop(columns='id').describe().T[['min','50%','max']])
print(train.loc[fit,'Sex'].value_counts())
# %% Define the metric | Расчёт ошибки
def score(rows, pred):
    return float(root_mean_squared_log_error(y.loc[rows], pred))

trials, preds = {}, {}
def record(name, pred):
    preds[name] = np.maximum(0, pred)
    trials[name] = score(val, preds[name])
    print(name, round(trials[name], 6))

assert score(fit, y.loc[fit]) == 0
# %% Median baseline | Медиана
record('median', np.full(len(val), y.loc[fit].median()))
# %% Constant in log space | Константа в логарифмах
z = np.log1p(y)
record('log_mean', np.full(len(val), np.expm1(z.loc[fit].mean())))
# %% Encode sex and remove IDs | Кодирование пола без ID
def encode(frame):
    x = frame.drop(columns='id')
    assert x.Sex.isin(['F','I','M']).all()
    return pd.get_dummies(x.assign(Sex=pd.Categorical(x.Sex, categories=['F','I','M'])), dtype=float)

X = encode(train[test.columns])
print(X.columns.tolist())
# %% Fit ridge on counts | Линейная регрессия по числу колец
models = {}
def estimate(model, x, rows, target, log=True):
    labels = z if log else y
    p = model.fit(x.loc[rows], labels.loc[rows]).predict(target)
    return np.expm1(p) if log else p

def run(name, model, x=X, log=True):
    models[name] = (model, x, log)
    record(name, estimate(model, x, fit, x.loc[val], log))

def ridge():
    return make_pipeline(StandardScaler(), Ridge(alpha=1))
run('ridge', ridge(), log=False)
# %% Fit ridge on log counts | Логарифм целевой переменной
run('log_ridge', ridge())
# %% Limit tree depth | Ограничение глубины дерева
run('tree', DecisionTreeRegressor(max_depth=6, random_state=4))
# %% Test smaller leaves | Проверка более глубокого дерева
run('tree10', DecisionTreeRegressor(max_depth=10, min_samples_leaf=20, random_state=4))
# %% Average random trees | Случайный лес
run('forest', RandomForestRegressor(n_estimators=40, min_samples_leaf=5, random_state=4))
# %% Randomize split thresholds | Случайные пороги
run('extra', ExtraTreesRegressor(n_estimators=60, min_samples_leaf=4, random_state=4))
# %% Start gradient boosting | Градиентный бустинг
def boost(leaves=15, steps=100, rate=.1):
    return HistGradientBoostingRegressor(max_leaf_nodes=leaves, max_iter=steps,
        learning_rate=rate, early_stopping=False, random_state=4)
run('boost', boost())
# %% Increase leaf budget | Увеличение числа листьев
run('wide', boost(31))
# %% Reduce step size | Уменьшение шага
run('slow', boost(31, 300, .05))
# %% Add shape features | Признаки формы
def shape(x):
    return x.assign(volume=x.Length*x.Diameter*x.Height,
                    roundness=x.Diameter/x.Length.clip(lower=.001),
                    relative_height=x.Height/x.Length.clip(lower=.001))

S = shape(X)
run('shape', boost(31, 300, .05), S)
# %% Compare weight fractions | Относительные массы
def fractions(x):
    mass = x['Whole weight'].clip(lower=.0001)
    return x.assign(shell_share=x['Shell weight']/mass, meat_share=x['Whole weight.1']/mass,
                    inner_share=x['Whole weight.2']/mass)

F = fractions(S)
run('fractions', boost(31, 300, .05), F)
# %% Blend tree ensembles | Усреднение ансамблей
parts = ['slow', 'fractions', 'extra']
def blend(arrays):
    return np.expm1(np.mean(np.log1p(arrays), axis=0))
record('blend', blend([preds[n] for n in parts]))
# %% Select by validation error | Выбор модели
best = min(list(models)+['blend'], key=trials.get)
chosen = parts if best == 'blend' else [best]
print(best, sorted(trials.items(), key=lambda x:x[1])[:3])
# %% Inspect validation residuals | Анализ ошибок валидации
def errors(rows, p):
    actual = y.loc[rows]
    groups = pd.cut(actual,[0,7,11,np.inf])
    return pd.DataFrame({'bias':p-actual, 'absolute':abs(p-actual)}).groupby(groups, observed=True).agg(
        count=('bias','size'), bias=('bias','mean'), mae=('absolute','mean'))
print(errors(val, preds[best]).round(3))
# %% Refit the winner | Переобучение выбранной модели
def refit(rows, target):
    outputs = []
    for name in chosen:
        model, x, log = models[name]
        xt = fractions(shape(target)) if x is F else shape(target) if x is S else target
        outputs.append(np.maximum(0, estimate(model, x, rows, xt, log)))
    return blend(outputs) if len(outputs)>1 else outputs[0]
# %% Evaluate once on held-out rows | Итоговая проверка
p = refit(dev, X.loc[hold])
trials['holdout'] = score(hold, p)
print(best, trials['holdout'])
# %% Check errors by ring count | Ошибки по числу колец
print(errors(hold, p).round(3))
# %% Predict the test set | Прогноз для теста
submission = template.copy()
submission['Rings'] = refit(train.index, encode(test))
print(submission.Rings.describe())
# %% Save scores and predictions | Сохранение оценок и прогнозов
submission.to_csv(out/'submission.csv', index=False)
(out/'trials.json').write_text(json.dumps(trials,indent=2)+'\n')
print(submission.shape)
