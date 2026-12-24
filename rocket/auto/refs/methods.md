# 手法の候補と文献のメモ(refs/methods.md)

朝のレビュー役(広い文献調査)と夜の Claude Code(狙いを絞った調査)が追記する。書き方は `auto/AUTONOMOUS.md` の9。

確認の度合い: **本文** = 本文で確認した / **要旨** = 要旨だけ / **二次** = ブログ・AI の調査報告など

## 手法の候補

| 追加日 | 手法 | 何に効きそうか(推測) | 根拠の文献 | 確認の度合い | 試した AEXP |
|---|---|---|---|---|---|
| 2026-12-01 | 分類器パネル(1系統1手法): Dummy、要約特徴量 + LR、catch22、QUANT、RDST、WEASEL 2.0、MultiRocket-Hydra、1NN-Euclid / DTW を同じ分割で比較 | どの種類の情報(水準・変化・局所形状・時期)が効くかの切り分け | Middlehurst, Schäfer & Bagnall 2024(Bake off redux)。資料A | 二次(資料Aの記述) | — |
| 2026-12-01 | QUANT(二分割の区間の分位点 + extremely randomised trees) | 時期を認識する区間法。60日なら区間 ≈ 60/30/15/7.5 日で開花後の前半/後半に対応 | Dempster, Schmidt & Webb 2024 DMKD(arXiv:2308.00928)。資料A | 二次 | — |
| 2026-12-01 | MultiRocket の MIPV(パターンの平均時刻)・LSPV(最長連続長) | 時期・乾燥の継続時間の情報を MiniRocket に加える | Tan et al. 2022 DMKD(arXiv:2102.00457)。資料A | 二次 | — |
| 2026-12-01 | HDC-MiniROCKET(時刻のハイパーベクトルで binding、s = 0 で MiniRocket と一致) | s = 0 と s > 0 の比較で「時期の情報が識別力を足すか」を見る | Schlegel, Neubert & Protzel(arXiv:2202.08055)。資料A | 二次 | — |
| 2026-12-01 | Ridge 係数の時間方向への逆射影 r(t)(PPV の加法分解) | MiniRocket がどの時刻を使っているかの記述 | 資料Aの推論(MiniRocket 版は未発表、ROCKET-LRP が近い) | 二次 | — |
| 2026-12-01 | 降雨後の減少率・drydown の時定数 τ の手作り特徴量 + 線形モデル | N_post の情報が ROCKET でなくても取れるかの基準線 | McColl et al. 2017/2018、Shellito et al. 2018。資料B・C | 二次 | — |
| 2026-12-01 | 条件付きロジスティック回帰(層 = 市町村×年)で単独効果と調整後効果を並べる | 特徴量どうしの重なりの切り分け、地域差の除去 | statsmodels ConditionalLogit。資料A・C | 二次 | — |
| 2026-12-01 | 相対的な土壌水分(PAW・偏差・FTSW の代用値)、過湿の積算(stress-day index の考え方) | 絶対値より相対値が収量と結びつく、転換畑の湿害 | Luo 2026、Sinclair & Ludlow 1986。資料C・D | 二次 | — |
| 2026-12-01 | 時間分解デコーディング(幅10〜15日の窓をずらす)+ max / cluster-mass 置換 | 時期の曲線と多重性の扱い | King & Dehaene 2014。資料A | 二次 | — |
| 2026-12-07 | 現地センサーの drydown の乾燥速度(差分、指数を当てはめない)を上昇量で割った圃場ごとの要約 | NP の「反応の大きさ」と切り離した乾きやすさの指標。雨の後1〜3日の短い窓でも安定(推測) | Shellito et al. 2018 HESS、Shellito et al. 2016 GRL | 本文 | Q-030(未実施) |
| 2026-12-07 | イベントごとの指数の当てはめ θ = A·exp(−t/τ) + θ_res(θ_res の制約・R² や τ の区間での採否) | τ の圃場ごとの中央値。ただし1〜3日では τ と θ_res を分けにくい(推測) | Dong et al. 2026 Remote Sensing、Shellito et al. 2016 | 本文 | Q-030(未実施) |
| 2026-12-14 | 選択込みの評価(入れ子の CV・max-T)と、評価した設定の数の報告 | 120件で多くの設定から選んだ AUC の楽観の大きさを示す。外での弱まり(EXP-056)の説明 | Varma & Simon 2006、Cawley & Talbot 2010、Ioannidis 2008 | 本文 / 本文(要約ツール経由)/ 要旨 | AEXP-036〜038・072(入れ子・max-T) |
| 2026-12-14 | 二値化しない目的変数(層の中の相対収量・収量差で重み付け)、または収量差の小さい層を除いた確認 | 2〜3圃場の層の中央値のラベルのノイズを減らす(推測) | MacCallum et al. 2002 | 要旨 | — (ユーザーの段階47 の次のステップ。自律側では回さない) |
| 2026-12-14 | AUC は fold ごとに計算して平均する(プールしない)。LOOCV を使う場合は rebalanced LOOCV | 小標本の CV の AUC の系統的な偏りを避ける。今の評価はすでに fold ごとの平均 | Parker et al. 2007、Austin et al. 2025 | 要旨 / 本文(要約ツール経由) | — (確認のみ) |
| 2026-12-21 | RocketPFN: ROCKET の特徴(1,000カーネルごとに 2,000 特徴)を表形式の基盤モデル TabPFN v2.5 に文脈内学習で入れ、10群の確率を平均(対象データで学習する重みなし) | 学習する重みが無いので、120件でも過学習しにくい器(推測)。ただし報告の上乗せは ROCKET に対し正解率 +0.018 で、A126 の (G3)「+0.06」には届かない | O'Rourke, Trisovic & Bertsimas 2026(arXiv:2606.21786) | 本文(要約ツール経由) | —(起票の基準を満たさない。ユーザーが基準をゆるめた場合だけの候補) |
| 2026-12-24 | リザバー計算(Echo State Network)の reservoir / output model space | 再帰の記憶で時間の並びを要約する、畳み込み・区間・距離と別の系統 | Bianchi ら 2018/2020(arXiv:1803.07870) | 式: 本文(要約ツール経由、逐語ではない)/ 値: 二次(要約ツールの要約)(2026-12-24 レビュー §6 で訂正) | AEXP-133(読み方3) |
| 2026-12-21 | (候補ではなく基準の材料)最新の TSC の比較での MiniRocket と最良の差の大きさ | UCR 112データで MiniRocket と HC2・MR-Hydra の差は正解率で約 0.01〜0.017。120件で見える大きさではない(推測)。AUROC の大きな差(0.906 vs 0.968)は Ridge の器が確率を出さないためと見られ(推測、未確認)、根拠にしない | Middlehurst, Schäfer & Bagnall 2024 DMKD | 本文(要約ツール経由) | AEXP-126 の (G3) の確認 |

## 文献

<!--
### 著者 (年). タイトル. 掲載誌. URL / DOI
- 確認の度合い: 本文 / 要旨 / 二次
- 論文の主張:
- このデータへの当てはめ(推測):
- 追加日・追加した役:
-->

### Shellito, P.J., Small, E.E., Colliander, A., Bindlish, R., Cosh, M.H., et al. (2016). SMAP soil moisture drying more rapid than observed in situ following rainfall events. Geophysical Research Letters 43(15), 8068–8075. https://doi.org/10.1002/2016GL069946
- 確認の度合い: 本文(著者最終稿 core.ac.uk/download/484079228.pdf)
- 論文の主張: 現地センサー(5 cm)17地点の τ の中央値 7.33日、SMAP 4.08日。降雨後1〜6日の SMAP の乾燥速度は現地の約2倍
- 方法(実装の根拠に使える): イベントは直前24時間の降雨 ≥ 5 mm で開始、その後の累積降雨 > 2 mm で終了、4日以上。開始・終了は土壌水分のピークの直後・次の上昇の直前に手で調整。θ(t) = A·exp(−t/τ) + θf を trust-region の最小二乗、θf は観測の範囲に制約。τ の68%区間が0を含まないイベントだけ採用(193 中 63)。現地は日値化、乾燥速度は差分で降雨後の日ごとの中央値
- このデータへの当てはめ(推測): 当てはめの採否で多くのイベントが落ちるので、1圃場16〜31日の雨の後の日では、τ を圃場ごとに安定して出せない可能性
- 追加日・追加した役: 2026-12-07、朝のレビュー役(下位の調査で確認)

### Shellito, P.J., Small, E.E., Livneh, B. (2018). Controls on surface soil drying rates observed by SMAP and simulated by the Noah land surface model. Hydrology and Earth System Sciences 22, 1649–1663. https://doi.org/10.5194/hess-22-1649-2018
- 確認の度合い: 本文(HTML 版)
- 論文の主張: 降雨からの時間が経つほど乾燥は遅く、乾燥速度は土壌水分と潜在蒸発量とともに増える
- 方法: 指数は当てはめず、差分で乾燥速度を求める。イベントは24時間 > 5 mm の降雨の後に始まり、次の ≥ 2 mm の降雨の前日に終わる、3日以上。負の値(上昇)はノイズとして残す。不確かさはブートストラップ
- このデータへの当てはめ(推測): NP(雨の後1〜3日の減少)を上昇量で割った「差分の乾燥速度」は、この方法に近い。τ の当てはめより安定
- 追加日・追加した役: 2026-12-07、朝のレビュー役(下位の調査で確認)

### McColl, K.A., Wang, W., Peng, B., Akbar, R., Short Gianotti, D.J., Lu, H., Pan, M., Entekhabi, D. (2017). Global characterization of surface soil moisture drydowns. Geophysical Research Letters. https://doi.org/10.1002/2017GL072819
- 確認の度合い: 二次(開けたのは著者の GitHub https://github.com/kaighin/tau だけ。出版社のページ・本文は開けていない)
- 方法(未確認、Dong et al. 2026 の引用による): 年のレンジの5%未満の上昇を無視、3回以上の観測、直前の上昇 ≥ 0.05、総減少が年のレンジの30%未満のイベントを除く
- 実装の根拠にはしない
- 追加日・追加した役: 2026-12-07、朝のレビュー役

### Dong, S., Zhu, Z., Zhang, J., Liu, Z., Wu, Q. (2026). Surface Soil Moisture Drydown over the Tibetan Plateau from SMAP: Consistency with In Situ Observations, Spatial Patterns and Controls. Remote Sensing 18(5), 814. https://doi.org/10.3390/rs18050814
- 確認の度合い: 本文(約8割)
- 論文の主張: τ の中央値は現地(5 cm)10.17日、SMAP 4.41日。現地の τ は深いほど長い
- 方法: 現地のイベントは年のレンジの1%未満の上昇を無視、3日以上連続の減少(最長40日)、総減少が年のレンジの10%以上(Bai et al. 2026 の引用、原典は未確認)。θ = A·exp(−t/τ) + θw を lmfit の Levenberg–Marquardt で、A ≥ 0、τ は 0〜50日、R² ≥ 0.7 で採用、3イベント未満の地点は除く、τ は中央値で要約
- 追加日・追加した役: 2026-12-07、朝のレビュー役(下位の調査で確認)

### Akbar, R., Short Gianotti, D.J., McColl, K.A., Haghighi, E., Salvucci, G.D., Entekhabi, D. (2018). Estimation of Landscape Soil Water Losses from Satellite Observations of Soil Moisture. Journal of Hydrometeorology 19(5), 871–889. https://doi.org/10.1175/JHM-D-17-0200.1
- 確認の度合い: 要旨(MIT DSpace のメタデータ。本文は取得できなかった)
- 論文の主張: SMAP の drydown から損失関数(−dθ/dt と θ の関係)を推定し、水分制限型とエネルギー制限型に分ける
- 追加日・追加した役: 2026-12-07、朝のレビュー役(下位の調査で確認)

### Bajgain, R., Kawasaki, Y., Akamatsu, Y., Tanaka, Y., Kawamura, H., Katsura, K., Shiraiwa, T. (2015). Biomass production and yield of soybean grown under converted paddy fields with excess water during the early growth stage. Field Crops Research 180, 221–227. https://doi.org/10.1016/j.fcr.2015.06.010
- 確認の度合い: 要旨
- 論文の主張: 転換畑で生育初期に過湿があると、その後を適湿に保っても25〜31%減収。葉面積の発達の制限で受光量と RUE が低下
- このデータへの当てはめ(推測): 開花後の窓だけを見る今の設計では、生育初期の過湿は入っていない(AEXP-056 の開花前20日は68件で結論が出ていない)
- 追加日・追加した役: 2026-12-07、朝のレビュー役(下位の調査で確認)

### Kubota, S., Nishida, K., Yoshida, S. (2023). Plant hydraulic resistance controls transpiration of soybean in rotational paddy fields under humid climates. Paddy and Water Environment 21(2), 219–230. https://doi.org/10.1007/s10333-022-00923-5
- 確認の度合い: 本文(約85%)
- 論文の主張: 石川県の転換畑で、降雨後に作土層に宙水が長く残り、その後に植物の通水抵抗が上がって蒸散が抑えられた。収量は測っていない
- このデータへの当てはめ(推測): 雨の後の減少が遅い(排水が悪い)圃場で生理的なストレスが出る、という NP の解釈の仮説の根拠になりうる
- 追加日・追加した役: 2026-12-07、朝のレビュー役(下位の調査で確認)

### Zukemura, Miyamoto, Osari (2023). Spatial Sensitivity and Calibration of 10HS Soil Moisture Sensors in Converted Paddy Fields for Practical Use. JARQ 57(4), 299–310.(DOI はページに記載なし)
- 確認の度合い: 本文
- 論文の主張: 転換畑8圃場の大豆作で、10HS の飽和に近い範囲の校正の誤差が大きく、校正式で VWC の最大値が約 0.44〜0.61 と変わる
- このデータへの当てはめ(推測): 上昇量や τ を圃場の間で比べると、センサーの校正の違いが混ざる。しきい値は圃場ごとの相対値が安全
- 追加日・追加した役: 2026-12-07、朝のレビュー役(下位の調査で確認)

### Roberts, D.R., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. Ecography 40, 913–929. https://doi.org/10.1111/ecog.02881
- 確認の度合い: 本文
- 論文の主張: 構造のあるデータでランダムな CV は楽観的になり、ブロック(グループ)の CV を勧める
- このデータへの当てはめ: 今の `muniCd` の GroupKFold の根拠として引用できる
- 追加日・追加した役: 2026-12-07、朝のレビュー役(下位の調査で確認)

- 2026-12-07 の調査で、現地の土壌水分センサーの動きと大豆の収量を圃場単位で直接結びつけた研究は見つからなかった(網羅的ではない)

### Varma, S., Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. BMC Bioinformatics 7:91. https://doi.org/10.1186/1471-2105-7-91
- 確認の度合い: 本文(PMC 版 https://pmc.ncbi.nlm.nih.gov/articles/PMC1397873 、要約ツール経由)
- 論文の主張: 40件(各クラス20)・6000特徴の帰無データで、CV の誤り率を最小にするようにパラメータを選んだ分類器の CV 誤り率は、真の 50% に対し平均 37.8%(Shrunken Centroids)・41.7%(SVM)。入れ子の CV はほぼ不偏(帰無で 54.2%)
- このデータへの当てはめ(推測): 120件で多くの NP の変形・設定を見てから報告した AUC は、外では下がると見込むべき。EXP-056 の 0.652 → 0.522 の考察に使える
- 追加日・追加した役: 2026-12-14、朝のレビュー役

### Cawley, G.C., Talbot, N.L.C. (2010). On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation. Journal of Machine Learning Research 11(70):2079–2107. https://www.jmlr.org/papers/v11/cawley10a.html
- 確認の度合い: 本文(JMLR の PDF、要約ツール経由)
- 論文の主張: 選択の基準の分散が大きいと、選択そのものが過学習する。その大きさは学習手法の差と同程度で、小さいデータで最も深刻。選択は当てはめの一部として各外側の fold の中で行う(入れ子)。ごく小さいデータでは選択をなくす(ベイズ的に積分する)方がよい
- このデータへの当てはめ(推測): 自律側の入れ子・max-T(A036〜A038・A072)はこの勧めに当たる。ただし候補の集合を結果を見て広げた分は補正できない
- 追加日・追加した役: 2026-12-14、朝のレビュー役

### Ioannidis, J.P.A. (2008). Why most discovered true associations are inflated. Epidemiology 19(5):640–648. https://doi.org/10.1097/EDE.0b013e31818131e7
- 確認の度合い: 要旨(PubMed https://pubmed.ncbi.nlm.nih.gov/18633328/ )
- 論文の主張: 検出力の低い研究で有意を基準に発見した効果は膨らむ。柔軟な解析と選択的な報告も膨らませる。対策は事前に決めた解析、全報告、再現の重視
- このデータへの当てはめ(推測): ユーザーの段階46 の OR 0.60・1.56 が105件で 0.92・1.02 に縮んだ形は、この型と矛盾しない
- 追加日・追加した役: 2026-12-14、朝のレビュー役

### MacCallum, R.C., Zhang, S., Preacher, K.J., Rucker, D.D. (2002). On the practice of dichotomization of quantitative variables. Psychological Methods 7(1):19–40. https://kuscholarworks.ku.edu/entities/publication/0ddcdfd4-332c-49ec-b81d-054383ee6331
- 確認の度合い: 要旨(DOI はページに無く、二次の書誌で 10.1037/1082-989X.7.1.19、未確認)
- 論文の主張: 量的変数を中央値などで二値化すると個人差の情報を失い、統計的な結論を誤らせやすい。二値化はほとんど正当化できない
- このデータへの当てはめ(推測): 2〜3圃場の層の中央値のラベルは、わずかな収量差で多収/低収が決まりノイズが大きい。ラベルのノイズは AUC を 0.5 に近づけるので、105件での不再現の一部を説明しうる(区別はできない)
- 追加日・追加した役: 2026-12-14、朝のレビュー役

### Parker, B.J., Günter, S., Bedo, J. (2007). Stratification bias in low signal microarray studies. BMC Bioinformatics 8:326. https://doi.org/10.1186/1471-2105-8-326
- 確認の度合い: 要旨(DOAJ https://doaj.org/article/f6d6d4215a4c494398c07867d8f9169c )
- 論文の主張: 学習とテストのクラスの割合のずれが負に相関し、信号の弱いデータで性能の推定が悲観的になる。AUC で特に大きく、10分割 CV で帰無でも 0.3 未満が出る。fold ごとの AUC を平均すると避けられる
- このデータへの当てはめ: 今の評価(fold の AUC の平均)はこの偏りを避けている
- 追加日・追加した役: 2026-12-14、朝のレビュー役

### Austin, G.I., Pe'er, I., Korem, T. (2025). Distributional bias compromises leave-one-out cross-validation. Science Advances 11(48):eadx6976. https://doi.org/10.1126/sciadv.adx6976
- 確認の度合い: 本文(PMC 版 https://pmc.ncbi.nlm.nih.gov/articles/PMC12662204/ 、要約ツール経由)
- 論文の主張: LOOCV では学習のラベルの平均が抜いた件のラベルと完全に逆相関し、学習の平均に寄る強く正則化したモデルで AUC が下に偏る(帰無で LR 平均 0.23)。leave-P-out でも P が大きいと弱まるが残る。対策は反対のラベルの1件も学習から除く rebalanced LOOCV(RebalancedCV パッケージ)
- このデータへの当てはめ(推測): fold の中では学習の平均は定数なので、fold ごとの AUC には影響しない。プールした AUC や LOOCV を使う場合に注意
- 追加日・追加した役: 2026-12-14、朝のレビュー役

### Gasch, C.K., Brown, D.J., Campbell, C.S., Cobos, D.R., Brooks, E.S., Chahal, M., Poggio, M. (2017). A Field-Scale Sensor Network Data Set for Monitoring and Modeling the Spatial and Temporal Variation of Soil Water Content in a Dryland Agricultural Field. Water Resources Research 53(12):10878–10887. https://doi.org/10.1002/2017WR021307
- 確認の度合い: 要旨(AGRIS https://agris.fao.org/search/en/records/65dff98f90674e46e6542b70 )
- 論文の主張: Cook Agronomy Farm(米国ワシントン州、37 ha の不耕起農場)の42地点×5深さ(30〜150 cm)の土壌水分・地温の公開データと補助データ(作付けの履歴、DEM など)
- このデータへの当てはめ(推測): 収量のデータは要旨に無く、深さ・気候・作物が違うので、外部の確認には使えない見込み
- 追加日・追加した役: 2026-12-14、朝のレビュー役

- 2026-12-14 の調査でも、多数の農家圃場の現地センサーの土壌水分と大豆の圃場収量を一緒に公開したデータは見つからなかった(英語中心の検索、網羅的ではない)

### Morrill, J., Fermanian, A., Kidger, P., Lyons, T. (2020, v2 2021). A Generalised Signature Method for Multivariate Time Series Feature Extraction. arXiv:2006.00873. https://arxiv.org/abs/2006.00873
- 確認の度合い: 要旨だけ(arXiv の要旨ページ、v2)
- 論文の主張(要旨): シグネチャ法(制御微分方程式の理論から来る多変量時系列の特徴抽出)の変種を「一般化シグネチャ法」の枠組みにまとめ、26 データセットの実験から領域によらない出発点となる設定の組み合わせを導き、多変量時系列分類のベンチマークで競合する性能を示した。どの拡張・窓・深さが良かったかは要旨には書かれていない
- このデータへの当てはめ(推測): A095 では枠組みだけを根拠にし、設定(時間 + lead-lag、深さ4、二分の7窓)は AI が計算の前に決めたもの(論文の推奨の組み合わせは本文未確認なので使っていない)。主ラベルの120件では NP・D とも偶然の水準(AEXP-095)
- 追加日・追加した役: 2026-12-18、夜の Claude Code

### Middlehurst, M., Schäfer, P., Bagnall, A. (2024). Bake off redux: a review and experimental evaluation of recent time series classification algorithms. Data Mining and Knowledge Discovery 38, 1958–2031. https://doi.org/10.1007/s10618-024-01022-1 (arXiv:2304.13029 v3 https://arxiv.org/html/2304.13029v3 )
- 確認の度合い: 本文(arXiv の HTML 版 v3、要約ツール経由。表の数値は要約ツールの抜き出しで、表を直接見てはいない)
- 論文の主張: UCR の112データ・30回の再抽出で、平均の正解率は HIVE-COTE 2 0.891、MultiROCKET+Hydra 0.884、RDST 0.876、MiniROCKET 0.874、WEASEL 2.0 0.874、Hydra 0.870、QUANT 0.867。畳み込みの群の中の差は小さいと書かれている。学習の件数 1〜99 の群の平均順位は HC2 2.70、MR-Hydra 3.68。AUROC は HC2 0.968、QUANT 0.962、MR-Hydra 0.913、MiniROCKET 0.906
- このデータへの当てはめ(推測): MiniRocket と最良の差は正解率で約 0.01〜0.017 で、120件(区間の半幅 約 0.06)では見えない大きさ。AUROC の差が大きいのは、ROCKET 系の RidgeClassifierCV が確率を出さない器で AUROC・NLL が不利に計算されるためと見られる(本文にこの説明は見当たらず、未確認)。ユーザーの研究は Ridge の決定関数で AUC を出すので、この AUROC の差を「MiniRocket を +0.06 上回る」根拠にはしない
- 追加日・追加した役: 2026-12-21、朝のレビュー役(資料A の二次の記述を一次で確認)

### O'Rourke, F.M., Trisovic, A., Bertsimas, D. (2026). RocketPFN: Accurate Time Series Classification via In-Context Learning. arXiv:2606.21786 (v1). https://arxiv.org/pdf/2606.21786
- 確認の度合い: 本文(arXiv の PDF v1、要約ツール経由。査読前のプレプリント)
- 論文の主張: ROCKET の特徴を 1,000カーネルずつの群に分け、各群(2,000 特徴)を TabPFN v2.5 で文脈内学習し、確率を平均する。対象データで学習するパラメータは無い。UCR と HC2 の比較が共通の92データで平均の正解率 0.900(G = 10)で HC2 0.900 と有意差なし(p 0.504)、ROCKET 0.882。MiniRocket・MultiRocket を特徴の抽出に使っても差は 0.006 未満。クラス数 10 以下に限る。学習の件数別の解析は無い。群の数などは調整していないと書いている
- このデータへの当てはめ(推測): 120件・2クラスは TabPFN の範囲内。学習する重みが無いので、少ない件数で Ridge の alpha を選ぶ器より過学習しにくい可能性はある。ただし報告の上乗せは ROCKET に対し +0.018(正解率、UCR の平均)で、A126 の (G3) の +0.06 に届かない。試すなら「探索」として、主の評価・置換1000回・leaderboard への記録が前提
- 追加日・追加した役: 2026-12-21、朝のレビュー役

### Dempster, A., Schmidt, D.F., Webb, G.I. (2022). HYDRA: Competing convolutional kernels for fast and accurate time series classification. arXiv:2203.13652 (v1). https://arxiv.org/abs/2203.13652
- 確認の度合い: 本文(arXiv の PDF v1 を pdftotext で読んだ。3.1〜3.3 節。掲載誌は本文からは確認していない)
- 論文の主張: 長さ9のランダムなカーネル(N(0, 1)、平均を引き絶対値の和で割る、バイアスなし)を g 群 × k 本(既定 64 × 8、dilation ごと)に分け、各時点で群の中の応答が最大・最小のカーネルを数える(最大は soft = 値を足す、最小は hard = 1を足す、クリップなし)。dilation は 2^0, 2^1, … で実効長が系列長まで、常に0で埋める。半分の群は1次差分にかける。分類器は scikit-learn の ridge 分類器。UCR で辞書型と ROCKET 系の中間の手法として高い精度と速さ
- 本文に無いもの(未確認): 特徴の尺度合わせ(公式コードの SparseScaler)、重みを dilation ごとに引き直すか
- このデータへの当てはめ: A132 で本文どおりに自作し NP に当てると 0.464(p 0.713)で当たらず、NP より低かった。NP の0の多い区間では全カーネルの応答が同点になり、最初のカーネルが数えられる(推測: 数え上げが0の時点の数に支配される)
- 追加日・追加した役: 2026-12-24、夜の Claude Code(A132)

### Bianchi, F.M., Scardapane, S., Løkse, S., Jenssen, R. (2018, v3 2020). Reservoir computing approaches for representation and classification of multivariate time series. arXiv:1803.07870. https://arxiv.org/abs/1803.07870
- 確認の度合い: 本文(arXiv の HTML 版 v3 を要約ツール経由で、IV-A 節まで逐語。PDF は取得できたが読めなかった)。それより後の節(実験の値・結果)は要約だけ
- 論文の主張(本文): 状態は h(t) = tanh(W_in x(t) + W_r h(t−1))(Eq. 2、漏れ・バイアスなし、正規のノイズ ξ を足してよい)。W_in・W_r は乱数で学習しない。超パラメータは R(ユニット数)・ρ(W_r のスペクトル半径、安定の境目に置く)・β(非零の割合)・ω(W_in の尺度)。表現は最後の状態、output model space(x(t+1) = U_o h(t) + u_o を ridge、Eq. 7)、reservoir model space(h(t+1) = U_h h(t) + u_h、Eq. 8)。reservoir model space は標本ごとの共分散の上位 D 固有ベクトルで状態を縮めてから当てはめる(III-B 節、Eq. 11・12)。双方向のリザバー(Eq. 13)
- 要約だけ(未確認): R = 800・ρ = 0.99・β = 0.25・ω = 0.15・ξ = 0.001 を実験で固定、ridge λ = 1.0(分類器)・5.0(model space)、D = 75、reservoir model space が全体の平均正解率で最良
- このデータへの当てはめ: A133 で式どおりに自作し(分布は一様を AI が選択)、NP に当てると reservoir model space 0.511(p 0.404)・output model space 0.479(p 0.645)で当たらず、NP より低かった。状態は tanh のほぼ線形の範囲で動き、Ridge の alpha は上限に張り付いた
- 追加日・追加した役: 2026-12-24、夜の Claude Code(A133)

- 2026-12-21 の調査でも、現地センサーの土壌水分と多数の農家圃場の大豆収量を結びつけた新しい研究は見つからなかった(英語中心の検索、網羅的ではない)

## 既存の調査資料(すべて AI が作った二次資料。根拠にする前に一次文献を確認する)

上の表の「資料A〜D」はこれを指す。

- 資料A: 「土壌水分研究の今後の方針」(2026-11-28)— 識別を「情報の種類と時期」の診断として書く方針、分類器パネル、CLR、時期の3層構え、4フェーズのロードマップ。**claude.ai のプロジェクトにだけある**(PC には無い)。要点は上の表に転記した。全文が必要なら `plan_queue.md` の「ユーザーへの相談」で朝のレビュー役に頼む
- 資料B: `rocket/Claude outputs/土壌水分 収量 先行研究 ROCKET 妥当性.md` — 現地センサー土壌水分と収量の先行研究の空白、ROCKET を選ぶ根拠、示すべき基準線(catch22・1NN-DTW・降雨後の減少率)
- 資料C: `rocket/Claude outputs/時系列と二値ラベルの直接評価手法.md` — 分類器を使わない直接検定(energy、max-T、IWT、FPCA、層別検定)
- 資料D: 「土壌水分のみによる大豆収量研究_先行研究と研究の空白」— 土壌水分だけで収量を説明した先行研究(Isard 1995、Irmak 2002 など)。**claude.ai のプロジェクトにだけある**
- ユーザーの Deep Research の報告: `rocket/docs/survey/`(.docx)
- 注意: 資料Aの冒頭には「今回は探索的な解析として進めてよい」というユーザーの決定(2026-11-28)が書かれている
