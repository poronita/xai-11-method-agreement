# Do two explanation methods agree?

**Question:** How much do impurity and permutation rankings overlap across model types?

## Result

![result](figure.png)

| model | spearman | top5_overlap | accuracy |
|---|---|---|---|
| random forest | 0.9542 | 1.0 | 0.958 |
| extra trees | 0.9168 | 1.0 | 0.993 |

Here the two rankings largely agree (Spearman above 0.9, same top five). Agreement does not show either is complete.

## Run it

```bash
pip install -r requirements.txt
python -m unittest -v
python experiment.py
```

`notebook.ipynb` is the same thing as a self-contained Kaggle notebook. No downloads needed.

## Keep in mind

Rank correlation says nothing about which ranking is right.

This is a small teaching study. The numbers describe this setup only, and an explanation of a
model is not evidence that a feature causes anything.
