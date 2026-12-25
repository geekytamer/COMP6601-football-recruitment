# Who should a football club sign?

COMP6601 final project, Sultan Qaboos University. Python 3.11.

## Quick run (about 5 minutes, no downloads)

```
pip install -r requirements.txt
python src/models.py
python src/report.py
python tests/test_report.py
```

## Full run

```
python src/download_footballdata.py
python src/download_players.py
python src/download_esd.py
python src/elo.py
python src/build_merged.py
python src/players.py
python src/features.py
python src/models.py
python src/nn_data.py
python src/nn_models.py
python src/tactical_fit.py
python src/recruitment.py
python src/fifa16.py
python src/report.py
```

`nn_models.py` needs an NVIDIA GPU and `requirements-nn.txt`; its results are already saved.
On Windows, set `PYTHONIOENCODING=utf-8` first.

## Tables and figures

| Report | Made by | Saved in |
|---|---|---|
| Table I | written by hand | |
| Tables II to V, Figs. 1 to 3 | `src/report.py` | `results/report/` |
| Fig. 4 | `src/recruitment.py` | `results/recruitment/liverpool_2015.png` |
| Fig. 5 | `src/recruitment.py` | `results/recruitment/validation_squad_change.png` |

## Data

Raw data are not included; the download scripts fetch them. The report used files from 7 December 2026.

- [European Soccer Database](https://www.kaggle.com/datasets/hugomathien/soccer) (Open Database License, which also covers `data/interim` and `data/processed`)
- [football-data.co.uk mirror](https://github.com/datasets/football-datasets) (PDDL)
- [FIFA 15-23 player data](https://www.kaggle.com/datasets/stefanoleone992/fifa-23-complete-player-dataset) (CC0)
- [Transfermarkt datasets](https://github.com/dcaribou/transfermarkt-datasets) (CC0)
