# Online shopper purchase prediction
MGT388 Deep Learning | Track A

The project compares a no-purchase rule, logistic regression and five neural networks. The selected network used 64 and 32 hidden units with a cutoff of 0.25. It found 147 of 286 purchases in the test set.

## Run the project
Extract the ZIP first. Open a terminal in the Project folder. Use Python 3.9 (used for the saved run) or Python 3.11 in a fresh environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m jupyter lab Online_Shopper_Final.ipynb
```

On Windows, use `py -3.11 -m venv .venv` and activate with `.venv\Scripts\activate` in Command Prompt. In Jupyter, select **Restart Kernel and Run All Cells**. The saved outputs are also available without running anything.

- Keep `data/online_shoppers_intention.csv` in place. The notebook also accepts the CSV beside it.
- Section 16 replaces `model/shopper.weights.h5` and `model/settings.json` with the current run. Work in a copy to preserve the submitted weights. Seed 42 fixes the split, but results may vary across hardware and library versions.
- See `Technical_Report.pdf` for the six-page report.

## Short demo with the saved weights
Run through section 12 to prepare the data and define the network. Skip training and run the following in a new cell. The rows show one non-buyer and one buyer for illustration. The full test results are in section 15.

```python
import json
config = json.loads(Path('model/settings.json').read_text())
demo_model = build_model(64, 'relu', 0.2, 0.0001, 'Adam', 0.001)
demo_model.optimizer.build(demo_model.trainable_variables)
demo_model.load_weights('model/shopper.weights.h5')
rows = [np.where(y_test == value)[0][0] for value in [0, 1]]
scores = demo_model.predict(X_test[rows], verbose=0).ravel()
display(pd.DataFrame({'Score': scores, 'Predicted': (scores >= config['cutoff']).astype(int),
                      'Actual': y_test[rows]}))
```

This example uses the submitted Wider architecture. If retraining selects another model, use the check in section 16 instead.

## References
- Sakar, C. & Kastro, Y. (2018). [Online Shoppers Purchasing Intention Dataset](https://doi.org/10.24432/C5F88Q). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The supplied CSV is unchanged. We remove duplicate rows in memory.
- [Python](https://docs.python.org/3/), [NumPy](https://numpy.org/doc/), [pandas](https://pandas.pydata.org/docs/) and [SciPy](https://docs.scipy.org/doc/scipy/) for data preparation and calculations.
- [scikit-learn](https://scikit-learn.org/stable/) for splitting, preprocessing, logistic regression and evaluation.
- [TensorFlow](https://www.tensorflow.org/) and [Keras](https://keras.io/) for training from scratch. [h5py](https://docs.h5py.org/) for weight storage. No pretrained checkpoints were used.
- [Matplotlib](https://matplotlib.org/), [Jupyter](https://jupyter.org/) and [IPython](https://ipython.org/) for plots and notebook output.
