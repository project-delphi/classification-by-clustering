| Dataset | Score | $n$ | $d$ | $C$ | Source |
|:--|:--|--:|--:|--:|:--|
| ***Classification*** | | | | | |
| Iris† | acc. | 150 | 4 | 3 | sklearn [@fisher1936iris] |
| Wine† | acc. | 178 | 13 | 3 | sklearn [@aeberhard1992wine] |
| Breast cancer† | acc. | 569 | 30 | 2 | sklearn [@street1993nuclear] |
| Digits† | acc. | 1,797 | 61 | 10 | sklearn [@alpaydin1998digits] |
| Two spirals† | acc. | 6,000 | 2 | 2 | synthetic [@lang1988learning] |
| Phoneme | acc. | 5,404 | 5 | 2 | OpenML 1489 [@elena1995phoneme] |
| Letter | acc. | 20,000 | 16 | 26 | OpenML 6 [@frey1991letter] |
| Adult | acc. | 48,842 | 108 | 2 | OpenML 1590 [@kohavi1996scaling] |
| HIGGS | acc. | 50,000\* | 28 | 2 | OpenML 23512 [@baldi2014searching] |
| Covertype | acc. | 50,000\* | 53 | 7 | UCI via sklearn [@blackard1999comparative] |
| Fashion-MNIST | acc. | 50,000\* | 784 | 10 | OpenML 40996 [@xiao2017fashion] |
| MiniBooNE | acc. | 100,000\* | 50 | 2 | OpenML 41150 [@roe2005boosted] |
| Readmission | AUC | 69,973 | 260 | 2 | OpenML 4541 [@strack2014impact] |
| ***Regression*** | | | | | |
| Diabetes† | $R^2$ | 442 | 10 | – | sklearn [@efron2004least] |
| Friedman-1† | $R^2$ | 5,000 | 10 | – | synthetic [@friedman1991multivariate] |
| kin8nm | $R^2$ | 8,192 | 8 | – | OpenML 189 [@rasmussen1996delve] |
| California | $R^2$ | 20,640 | 8 | – | StatLib via sklearn [@pace1997sparse] |
| Superconduct | $R^2$ | 21,263 | 79 | – | OpenML 44148 [@hamidieh2018data] |
| MSD Year | $R^2$ | 50,000\* | 90 | – | OpenML 44027 [@bertin2011million] |
| SGEMM | $R^2$ | 100,000\* | 14 | – | OpenML 44961 [@nugteren2015cltune] |
| ***Business and finance*** | | | | | |
| Bank marketing | AUC | 45,211 | 50 | 2 | OpenML 1461 [@moro2014data] |
| Motor claims | AUC | 50,000\* | 47 | 2 | OpenML 41214 [@noll2018case] |
| Polish bankruptcy | AUC | 43,405 | 65 | 2 | UCI 365 [@zieba2016ensemble] |
| Taiwan bankruptcy | AUC | 6,819 | 94 | 2 | UCI 572 [@liang2016financial] |
| Credit default | AUC | 30,000 | 23 | 2 | OpenML 42477 [@yeh2009comparisons] |
| Audit risk | acc. | 776 | 54 | 2 | UCI 475 [@hooda2018fraudulent] |
| Dow Jones | acc. | 750 | 38 | 2 | UCI 312 [@brown2013dynamic] |
| Airline delays | acc. | 100,000\* | 611 | 2 | OpenML 1169 [@ikonomovska2011learning] |
| Loss reserving | $R^2$ | 3,214 | 19 | – | CAS Schedule P [@meyers2011loss] |
| Black Friday | $R^2$ | 100,000\* | 81 | – | OpenML 41540 [@blackfriday2019] |
