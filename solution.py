import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier


def Textfeatures(query, title):
    q = set(query.split())
    t = set(title.split())
    common = len(q & t)
    stems = {word[:4] for word in q} & {word[:4] for word in t}
    grams = {query[i:i+3] for i in range(len(query) - 2)}
    overlap = sum(g in title for g in grams)
    return (len(title), common / max(len(q), 1), common / max(len(t), 1),
            len(stems) / max(len(q), 1),
            overlap / max(len(grams), 1))


def features(df):
    x = df[['pctr', 'price', 'item_age_days', 'category', 'user_views_7d',
            'user_item_views_7d', 'user_item_hours_since_view', 'user_logcat_views_7d',
            'user_logcat_view_share_7d', 'user_logcat_hours_since_view',
            'price_vs_user_logcat_median_7d']].copy()
    x['user_price_diff'] = x.price_vs_user_logcat_median_7d.abs()
    group = df.search_id
    g = df.groupby('search_id', sort=False)
    x['size'] = g.pctr.transform('size')
    x['seen'] = g.user_item_views_7d.transform('sum')
    x['view_share'] = x.user_item_views_7d / x.seen.clip(lower=1)
    x['pctr_mean'] = g.pctr.transform('mean')
    x['pctr_std'] = g.pctr.transform('std')
    x['pctr_z'] = (x.pctr - x.pctr_mean) / (x.pctr_std + 0.00001)
    x['pctr_gap'] = g.pctr.transform('max') - x.pctr
    x['pctr_rank'] = g.pctr.rank(ascending=False)
    x['price_rank'] = g.price.rank(pct=True)
    x['price_diff'] = np.log1p(x.price) - np.log1p(g.price.transform('median'))
    x['price_dist'] = x.price_diff.abs()
    x['age_rank'] = g.item_age_days.rank()
    x['age_diff'] = np.log1p(x.item_age_days) - np.log1p(g.item_age_days.transform('median'))

    def chistit(s):
        return s.fillna('').str.lower().str.replace('ё', 'е').str.replace(r'\W+', ' ', regex=True).str.strip()

    query = chistit(df['query'])
    title = chistit(df.title)
    cols = ['title_len', 'recall', 'precision', 'stem_match', 'trigrams']
    values = [Textfeatures(q, t) for q, t in zip(query, title)]
    x[cols] = np.asarray(values, dtype='float32')

    x['match_diff'] = x.trigrams - x.trigrams.groupby(group).transform('mean')
    x['match_rank'] = x.trigrams.groupby(group).rank(ascending=False)
    x['title_diff'] = x.title_len - x.title_len.groupby(group).transform('mean')
    x['price_std'] = np.log1p(x.price).groupby(group).transform('std')
    x['user_price_rank'] = x.user_price_diff.groupby(group).rank()
    x['same_age'] = group.groupby([group, (x.item_age_days * 24).round()]).transform('size')
    matched = x.recall == 1
    median = x.price.where(matched).groupby(group).transform('median')
    x['match_price'] = np.log1p(x.price) - np.log1p(median)
    x['match_pctr'] = x.pctr - x.pctr.where(matched).groupby(group).transform('mean')
    x['match_best'] = x.trigrams.groupby(group).transform('max') - x.trigrams
    x['stem_diff'] = x.stem_match - x.stem_match.groupby(group).transform('mean')
    x['pctr_rel'] = x.pctr / (x.pctr_mean + 0.00001)
    x['same_view_count'] = group.groupby([group, x.user_logcat_views_7d]).transform('size')
    x['precision_rank'] = x.precision.groupby(group).rank(ascending=False)
    x['stem_rank'] = x.stem_match.groupby(group).rank(ascending=False)
    x['similar_rank'] = x.pctr.groupby([group, x.stem_match]).rank(ascending=False)
    x['price_center_rank'] = x.price_dist.groupby(group).rank()
    return x.astype('float32')


def train_model(df, x):
    y = df.target
    rank = y.groupby(df.search_id).rank(ascending=False, method='first')
    gain = (y / np.log2(rank + 1)).where(rank <= 10, 0)
    ideal = gain.groupby(df.search_id).transform('sum')
    weights = y.clip(lower=1) / ideal
    model = HistGradientBoostingClassifier(max_iter=160, learning_rate=0.08,max_leaf_nodes=15, min_samples_leaf=100,l2_regularization=2, early_stopping=False,random_state=42)
    model.fit(x, y > 0, sample_weight=weights)
    return model


def read_data(path):
    columns = pd.read_csv(path, nrows=0).columns
    text = ['search_id', 'item_id', 'query', 'title']
    types = {c: 'float32' for c in columns if c not in text}
    return pd.read_csv(path, dtype=types)


if __name__ == '__main__':
    train = read_data('train.csv.gz')
    active = train.groupby('search_id').target.transform('max') > 0
    train = train[active].reset_index(drop=True)
    model = train_model(train, features(train))
    test = read_data('test.csv.gz')
    test['score'] = model.predict_proba(features(test))[:, 1]
    keys = ['search_id', 'item_id']
    sample = pd.read_csv('sample_submission.csv', usecols=keys)
    result = sample.merge(test[keys + ['score']], on=keys, how='left', validate='one_to_one')
    result.to_csv('submission.csv', index=False)
