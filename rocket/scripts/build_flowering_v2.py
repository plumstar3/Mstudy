"""
開花日を元Excel(2015〜2018年)の記載(旬を含む)で更新する(段階58、D-038)。

開花日の決め方(上から順):
  obs        DB(Questionaire.flower_date)の実測
  obs_excel  元Excel に日付がある(DB では欠測だった件)
  dekad      元Excel に「8月中旬」などの範囲がある → 予測日を範囲に収めた日
  pred       記載がない → 予測日(播種日の通日による回帰。N1・N3(2015年)を除いた461件で作り直したもの)
AUC・収量ラベルは使わない。既存のファイルは変更しない。

入力(読み取り専用): 大豆元データ/ の4つの Excel、data/raw/FieldData_fieldid.db、
                    data/processed/field_year_labeled.csv、flowering_pred_64.csv
出力: data/processed/flowering_dates_v2.csv(元Excel の全圃場)
      data/processed/field_year_labeled_v2.csv(field_year_labeled.csv と同じ行・同じ順、開花日の列だけ更新)

実行: rocket\\venv_rocket\\Scripts\\python rocket\\scripts\\build_flowering_v2.py
"""
import calendar
import os
import re
import sqlite3
import sys
import unicodedata

import numpy as np
import openpyxl
import pandas as pd
from openpyxl.utils import column_index_from_string as col
from openpyxl.utils.datetime import from_excel

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(SCRIPTS_DIR)
sys.path.insert(0, SCRIPTS_DIR)
import eval_flowering_raw_seed as ev  # noqa: E402
import fit_flowering_rf as rfm  # noqa: E402

SRC = os.path.join(ROCKET_DIR, '大豆元データ')
DB = os.path.join(ROCKET_DIR, 'data', 'raw', 'FieldData_fieldid.db')
PROC = os.path.join(ROCKET_DIR, 'data', 'processed')
LABELED = os.path.join(PROC, 'field_year_labeled.csv')
PRED64 = os.path.join(PROC, 'flowering_pred_64.csv')
OUT_DATES = os.path.join(PROC, 'flowering_dates_v2.csv')
OUT_LABELED = os.path.join(PROC, 'field_year_labeled_v2.csv')

# 年: (ファイル, シート, 播種日の列, 開花日の列, 見出しの行, データの開始行)。圃場名は A 列
BOOKS = {
    2015: ('2015/多収プロ/2015アンケートまとめJuly-神戸大.xlsx', 'Sheet1', 'DA', 'HH', 12, 13),
    2016: ('2016/多収プロ/2016アンケートまとめver1.3神戸大.xlsx', 'Sheet1', 'DA', 'GU', None, 3),
    2017: ('2017/多収プロ/2017多収阻害アンケートまとめ神戸大.xlsx', 'Sheet1', 'DB', 'HC', None, 3),
    2018: ('2018/2018実証試験調査および管理状況アンケート（集計データ）20190727.xlsx', '2018アンケート集計', 'BG', 'EQ', 9, 10),
}
N_TRAIN = 463
DROP_TRAIN = [(510, 2015), (524, 2015)]                    # N1・N3(出芽良否「③ 悪い(59%以下)」)
# 4.1 の表に無い文字のまま、範囲を読まずに残すと決めた圃場(D-038、2026-12-26 ユーザー了承)
UNREAD_OK = {(2015, 'C1'), (2016, 'I7'), (2016, 'I8'), (2018, 'B03'), (2018, 'B04'), (2018, 'F05'), (2018, 'J11'), (2018, 'J16')}
NOTE_UNREAD = '記載はあるが 4.1 の表に無い'


def nfkc(v):
    return re.sub(r'\s', '', unicodedata.normalize('NFKC', str(v)))


def cell_text(v):
    """セルの値を文字にする。日付・シリアル値は月と日だけを使う(ファイルの年はずれている)。"""
    if v is None:
        return '', ''
    if isinstance(v, (int, float)):
        v = from_excel(v)
    if hasattr(v, 'month'):
        return f'{v.month}/{v.day}', f'{v.month}月{v.day}日'
    return str(v).strip(), nfkc(v)


def parse_range(text, year):
    """4.1 の表。戻り値: (最初の日, 最後の日, 推定か)。記載なしは None、表に当てはまらなければ ValueError。"""
    est = '(推定)' in text
    t = text.replace('(推定)', '').replace('〜', '~')
    t = re.sub(r'旬日$', '旬', t)                           # 記入欄の「日」が残ったもの(「8月上旬日」)
    if t in ('', '月日'):
        return None
    if t == '7月中~下旬':
        return pd.Timestamp(year, 7, 11), pd.Timestamp(year, 7, 31), est
    m = re.fullmatch(r'(\d{1,2})月(上旬|中旬|下旬|頭頃|末)', t)
    if m:
        mo = int(m[1])
        last = calendar.monthrange(year, mo)[1]
        a, b = {'上旬': (1, 10), '中旬': (11, 20), '下旬': (21, last), '頭頃': (1, 5), '末': (26, last)}[m[2]]
        return pd.Timestamp(year, mo, a), pd.Timestamp(year, mo, b), est
    m = re.fullmatch(r'(\d{1,2})月(\d{1,2})日', t)
    if m:
        d = pd.Timestamp(year, int(m[1]), int(m[2]))
        return d, d, est
    raise ValueError(text)


def read_books():
    rows = []
    for year, (path, sheet, c_seed, c_fl, head, start) in BOOKS.items():
        wb = openpyxl.load_workbook(os.path.join(SRC, path), data_only=True, read_only=True)
        data = list(wb[sheet].iter_rows(values_only=True))
        wb.close()

        def get(r, c):
            return r[col(c) - 1] if len(r) >= col(c) else None
        hs, hf = ([' '.join(nfkc(get(r, c)) for r in data[:start - 1] if get(r, c) is not None)] for c in (c_seed, c_fl))
        if '播種日' not in hs[0] or '開花日' not in hf[0]:
            raise SystemExit(f'{year}: 見出しが播種日・開花日でない: {hs} / {hf}')
        for r in data[start - 1:]:
            name = nfkc(r[0]) if r[0] is not None else ''
            if not re.fullmatch(r'[A-Z]+\d+', name):
                continue
            raw, text = cell_text(get(r, c_fl))
            rows.append({'year': year, 'place': name, 'excel_raw': raw, 'text': text, 'seed_text': cell_text(get(r, c_seed))[1]})
    x = pd.DataFrame(rows)
    assert not x.duplicated(['year', 'place']).any()
    return x


def fit_models():
    """d2f = b0 + b1 × 播種日の通日。更新前(463件)と更新後(N1・N3 を除く461件)。"""
    q, w, _, dl = ev.load_raw()
    tr, _ = ev.build(q, w, dl)
    assert len(tr) == N_TRAIN
    drop = np.array([(a, b) in DROP_TRAIN for a, b in zip(tr.field_id, tr.year)])
    assert drop.sum() == 2 and (tr[drop].place.isin(['N1', 'N3'])).all()

    def fit(d):
        return np.linalg.lstsq(rfm.X_seed(d), d['d2f'].values, rcond=None)[0]
    return fit(tr), fit(tr[~drop])


def predict(seed, b):
    s = pd.to_datetime(seed)
    d = np.round(b[0] + b[1] * s.dt.dayofyear)
    return s + pd.to_timedelta(d, unit='D')


def build_dates():
    x = read_books()
    conn = sqlite3.connect(f'file:{DB}?mode=ro', uri=True)
    q = pd.read_sql('SELECT field_id, place, year, breed, seed_date_raw, flower_date FROM Questionaire', conn)
    conn.close()
    d = x.merge(q, on=['year', 'place'], how='left', validate='one_to_one', indicator=True)
    assert (d._merge == 'both').all()
    d['field_id'] = pd.to_numeric(d.field_id).astype('Int64')
    d['obs'] = pd.to_datetime(d.flower_date)
    # 記載を範囲にする
    lo, hi, est, note, bad = [], [], [], [], []
    for r in d.itertuples():
        a = b = pd.NaT
        e, n = False, ''
        try:
            v = parse_range(r.text, r.year)
            if v is not None:
                a, b, e = v
        except ValueError:
            if pd.notna(r.obs):
                n = '元Excel の記載は頃・期間などの文字(DB の実測を使う)'
            elif (r.year, r.place) in UNREAD_OK:
                n = NOTE_UNREAD
            else:
                bad.append((r.year, r.place, r.excel_raw))
        lo.append(a), hi.append(b), est.append(e), note.append(n)
    if bad:
        raise SystemExit(f'4.1 の表に当てはまらない文字がある。推測で読まずに止める: {bad}')
    d['range_start'], d['range_end'], d['is_estimated'], d['note'] = lo, hi, est, note
    # 予測
    b1, b2 = fit_models()
    p64 = pd.read_csv(PRED64, encoding='utf-8-sig')
    seed = pd.to_datetime(d.seed_date_raw)
    assert not p64.seed_imputed.any()
    d['p1'], d['p2'] = predict(seed, b1), predict(seed, b2)
    chk = p64.merge(d[['field_id', 'year', 'p1']], on=['field_id', 'year'], how='left')
    assert (pd.to_datetime(chk.pred_flower_date) == chk.p1).all(), '更新前の予測が flowering_pred_64.csv と合わない'
    # 使う開花日
    fd, src = [], []
    for i, r in enumerate(d.itertuples()):
        if pd.notna(r.obs):
            f, s = r.obs, 'obs'
        elif pd.notna(r.range_start) and r.range_start == r.range_end:
            f, s = r.range_start, 'obs_excel'
        elif pd.isna(r.p2):
            f, s = pd.NaT, pd.NA
            if pd.notna(r.range_start):
                d.loc[i, 'note'] = '範囲の記載はあるが、播種日が無く予測できない'
        elif pd.notna(r.range_start):
            f, s = min(max(r.p2, r.range_start), r.range_end), 'dekad'
            if f != r.p2:
                d.loc[i, 'note'] = f'予測日 {r.p2:%Y-%m-%d} を範囲に収めた'
        else:
            f, s = r.p2, 'pred'
        fd.append(f), src.append(s)
    d['flower_date_new'], d['flower_source'] = pd.to_datetime(pd.Series(fd)), pd.array(src, dtype='string')
    return d, b1, b2


def ymd(s):
    return pd.to_datetime(s).dt.strftime('%Y-%m-%d')


def main():
    d, b1, b2 = build_dates()
    out = pd.DataFrame({'field_id': d.field_id, 'year': d.year, 'place': d.place, 'breed': d.breed, 'seed_date_raw': d.seed_date_raw,
                        'excel_raw': d.excel_raw, 'range_start': ymd(d.range_start), 'range_end': ymd(d.range_end),
                        'is_estimated': d.is_estimated, 'flower_date_obs': ymd(d.obs), 'flower_date_pred_v1': ymd(d.p1),
                        'flower_date_pred_v2': ymd(d.p2), 'flower_date': ymd(d.flower_date_new), 'flower_source': d.flower_source,
                        'note': d.note})
    out.to_csv(OUT_DATES, index=False, encoding='utf-8-sig')
    # ラベルの表: 開花日の列だけ変える
    df = pd.read_csv(LABELED, dtype={'muniCd': str}, encoding='utf-8-sig', float_precision='round_trip')
    for c in [c for c in df.columns if c.startswith('label_')]:
        df[c] = pd.to_numeric(df[c]).astype('Int64')
    keys = pd.MultiIndex.from_frame(df[['field_id', 'year']])
    o = out.dropna(subset=['field_id']).set_index(['field_id', 'year']).reindex(keys)
    assert o.flower_date.notna().all()
    miss = o.flower_date_obs.isna().values
    assert (df.flower_date_obs.fillna('') == o.flower_date_obs.fillna('').values).all()
    df['flower_date_pred'] = np.where(miss, o.flower_date_pred_v2.values, None)
    df['flower_date'] = o.flower_date.values
    df['flower_source'] = o.flower_source.values
    df['flower_range_start'] = o.range_start.values
    df['flower_range_end'] = o.range_end.values
    df.to_csv(OUT_LABELED, index=False, encoding='utf-8-sig')
    # 開花日の列以外が元と1文字も変わらないこと
    a = pd.read_csv(LABELED, dtype=str, encoding='utf-8-sig', keep_default_na=False)
    b = pd.read_csv(OUT_LABELED, dtype=str, encoding='utf-8-sig', keep_default_na=False)
    same = [c for c in a.columns if c not in ('flower_date_pred', 'flower_date', 'flower_source')]
    assert a[same].equals(b[same]), '開花日以外の列が変わった'
    print(f'予測式: 更新前(463件) {b1[0]:.3f} {b1[1]:+.4f} × 通日、更新後(461件) {b2[0]:.3f} {b2[1]:+.4f} × 通日')
    print(f'出力: {OUT_DATES}({len(out)}行){out.flower_source.value_counts(dropna=False).to_dict()}')
    print(f'出力: {OUT_LABELED}({len(df)}行){df.flower_source.value_counts(dropna=False).to_dict()}、開花日以外の列は元と同じ')
    print('表に無い文字で範囲を読まなかった圃場:')
    print(out[out.note == NOTE_UNREAD][['field_id', 'year', 'place', 'excel_raw', 'flower_date', 'flower_source']].to_string(index=False))


if __name__ == '__main__':
    main()
