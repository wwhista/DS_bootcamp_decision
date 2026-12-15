Для запуска использовался Python 3.12.

```bash
git clone https://github.com/wwhista/DS_bootcamp_decision.git
cd DS_bootcamp_decision
python -m pip install numpy==2.3.5 pandas==3.0.1 scikit-learn==1.10.0
```

скачайте архив с данными по ссылке из условия. Распакуйте его и скопируйте четыре файла в корень репозитория.

- `train.csv.gz`  обучающая выборка с метками `target`
- `test.csv.gz`  тестовая выборка
- `sample_submission.csv`  шаблон ответа
- `pack_submission.py`  скрипт упаковки от организаторов

файлы с расширением `.gz` оставьте сжатыми.

```bash
python solution.py
python pack_submission.py submission.csv --candidates test.csv.gz --output submission-top10.txt
```

первая команда обучает модель и записывает в `submission.csv` оценку `score` для каждой пары `search_id, item_id`. Вторая упаковывает первые десять объявлений каждой выдачи в `submission-top10.txt`.

`HistGradientBoostingClassifier` предсказывает, совершит ли покупатель действие. Модель учитывает `pctr`, цену и возраст объявления, историю просмотров и совпадения слов и фрагментов запроса с заголовком. Часть признаков показывает, как объявление выглядит на фоне других в той же выдаче.


