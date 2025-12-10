# TREE BASED METHODS
## Libraries used:
```python
import os
import polars as pl
import pandas as pd
import matplotlib.pyplot as plt

from os import getenv
from pathlib import Path
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import (
    DecisionTreeClassifier,
    plot_tree,
)
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix
)
```

## Reading data
For this report I will analyse the OJ dataset. The OJ dataset contains data on orange juice purchases, 
including customer demographics, product attributes, loyalty measures, and price differences between two brands 
(CH and MM). Our goal is to predict which brand the customer purchased (Purchase = CH or MM) based on the other 
variables.

As the exercise advised, the training set is composed of 800 randomly chosen observations.

## Creating the first tree:
*Figure 1: classification tree*
![tree](IMAGES/tree.png)
This is the first unpruned tree I created using the *DecisionTreeClassifier* on the train test and then making 
predictions. It has an accuracy of about 74.8%, however we can clearly see in the picture that the tree is overfitting. 
to the training data as it grows deep (161 leaves) and is hard to interpret. The node colors show that most leaves are 
nearly pure, meaning the tree is memorizing training patters rather than learning general rules. 
This motivates pruning to obtain a smaller, more interpretable tree.

## Text summary
I then produced a text summary of the tree using the export_text function.

Among the first branches we have the following terminal node:
```text
|--- LoyalCH <= 0.48
|   |--- LoyalCH <= 0.05
|   |   |--- class: MM
```
One observation corresponds to the node if LoyalCH is lower or equal than 0.05, then predict Purchase = MM, this means 
that customers with low loyalty to CH company will most likely purchase MM juice.  

## Confusion matrix
```text 
Confusion matrix:
 [[136  29]
 [ 39  66]]
 ```
The confusion matrix shows that 136 classification were correctly classified as CH and 66 correctly as MM. However, 
there were 68 incorrect classification out of 270 total observations. These incorrect classifications are slightly 
imbalanced so that the model is better at predicting CH rather than MM, there is a bias towards the CH class.

## Pruning
In this section I use cost-complexity pruning to determine the optimal size for the tree. I first compute the pruning 
path and then apply cross-validation on training set to select the alpha that gives the best performance.

*Figure 2: pruning curve*
![pruning](IMAGES/pruning_plot.png)

Figure 2 shows how total impurity increases as alpha increases meaning the tree becomes heavily penalised for having 
many leaves. Thus, it needs a small alpha to be pruned aggressively.

To determine the optimal tree I performed a 10.fold cross-validation over all alphas from pruning path. Using this I 
obtained the best alpha of value 0.00716. The final pruned tree is represented in Figure 3:

*Figure 3: pruned tree*
![prun_tree](IMAGES/tree_pruning.png)

On this tree the first split is based on customer loyalty which makes a lot of sense as it is very determinant variable.
This tree is much more interpretable and it clearly avoids overfitting.

## Comparing performance:
```text
Training error (unpruned):  0.006
Training error (pruned):  0.157
Test error (unpruned):  0.252
Test error (pruned):  0.189
```
We can observe clearly better results for the pruned tree. For the unpruned tree the training error is significantly 
lower, which once again shows overfiting. But this higher training error for the pruned tree is paid off by better test 
error performance with an accuracy of 25.2% rather than the 18.9% accuracy of the unpruned tree.

# SELECTION AND REGULARIZATION
For this report I am going to work through selection and regularization methods with the College dataset of the ISLP 
book.

## Libraries used:
```python
import os
import polars as pl
import matplotlib.pyplot as plt
import numpy as np

from os import getenv
from pathlib import Path
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, RidgeCV, Lasso, LassoCV
from sklearn.metrics import mean_squared_error
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
```

## Linear regression
First I was asked to perform linear regression and fit it to the training data to see the test error. For this I firstly
dropped the university names as it is not relevant for my inference and then encoded private as 1 and public as 0. Then,
I divided the data into train and test with the sklearn library. I used Apps as the response and all the other variables 
as regressors.

```text
Training MSE:  971415.309
Test MSE:  1371707.747
```
These values are large because the response variable itself takes really large values so an error can produce squared 
errors in the millions. That being said, the test error is much higher than the training error which may imply 
overfitting to the training set.

## Ridge Regression
*Figure 1: ridge shrinkage path*
![shrinkage_ridge](IMAGES/ridge_shrinkage_path.png)

In figure 1 we observe the shrinkage path of all the variables after running ridge regression. From this figure we can 
already infer the most relevant variables (like Apps, enroll or Top10perc) but here are the nummerical results:

```text
=== Ridge Regression Results ===
Best lambda (alpha): 0.001

Coefficients:
  Accept          :  4306.6001
  Enroll          : -1372.8891
  Top10perc       :  1028.3982
  Top25perc       :  -380.6369
  F.Undergrad     :   529.9117
  P.Undergrad     :    37.5073
  Outstate        :  -317.9279
  Room.Board      :   108.7299
  Books           :    -3.6582
  Personal        :    -1.0222
  PhD             :  -168.2810
  Terminal        :   -20.0571
  S.F.Ratio       :    36.5901
  perc.alumni     :     5.7278
  Expend          :   323.4553
  Grad.Rate       :    97.8463
  Private_bin     :  -211.9705
```
From these results we can infer a couple of things. The best alpha is 0.001, which is pretty small and indicates that 
the ridge regularization barely shrinks the coefficients, which means it is very similar to the OLS. The data gives no 
penalty to having a lot of variables. The largest coefficients showcase the strongest associations with the response, 
they are: Accept, Top10Percent, Expend, and F.Undergrad. Same goes for negative associations like Enroll or Private_bin.

```text
Train MSE: 971415.308
Test MSE : 1371707.746
```
From the train and test MSE I got very similar results from the OLS which also indicates similarity with OLS model.

## Lasso Regression
*Figure 2: Lasso regression shrinkage path*
![lasso](IMAGES/lasso_shrinkage.png)
The shrinkage path for Lasso regression is very similar to the ridge one but the variables go to 0 faster, however it 
does not give us new information about regularization.

```text
=== Lasso Regression Results ===
Best lambda (alpha): 0.001

Coefficients:
  Accept          :  4306.6576
  Enroll          : -1372.9725
  Top10perc       :  1028.4146
  Top25perc       :  -380.6485
  F.Undergrad     :   529.9433
  P.Undergrad     :    37.5043
  Outstate        :  -317.9310
  Room.Board      :   108.7234
  Books           :    -3.6574
  Personal        :    -1.0211
  PhD             :  -168.2811
  Terminal        :   -20.0542
  S.F.Ratio       :    36.5873
  perc.alumni     :     5.7289
  Expend          :   323.4496
  Grad.Rate       :    97.8427
  Private_bin     :  -211.9690
```
For the numerical results of the regression, they are also very close to the ridge regression also having the same best 
alpha. This means that there is no variable that should definitely be excluded as the main difference between lasso and 
ridge is that lasso accounts for which variables should be dropped out of the dataset making them go to 0 faster. But in
this case for  this dataset it is not so clear.

```text
Lasso Train MSE: 971415.308
Lasso Test MSE : 1371698.613
```
We observe the same results as for the other figures as the test MSE only decreases by a small factor.

## Principal Component Regression
*Figure 3: screeplot*
![scree](IMAGES/scree.png)
From the plot we can see that the best principal components to use are 17, which is the number of variables which means
that the dataset relations cannot be explained by fewer components in lower dimensions, PCR is still not better at 
predicting applications than OLS. This can also be seen by the numerical results:

```text
Best number of components: 17
PCR Train MSE: 971415.3086714536
PCR Test MSE : 1371707.746780207
```
The MSE's also do not change drastically which means that PCR cannot regularize the dataset by making principal 
components.

## Comparison of the four models

*Figure 4: comparison of MSE's of four models*
![comparison](IMAGES/model_comparison_mse.png)

From Figure 4 it is seen that the four models behave similarly in terms of test accuracy which means that variables 
cannot be taken out of the regression as they are important altogether to explain the number of applications a 
university receives in the US.

# Imputation, Clustering, & Recommender systems
For this exercise I am going to analyse the USArrests dataset in order to make assumptions about crime rates in the 
different states of the US.

## Libraries used:
```python
import os
import pandas as pd
import polars as pl
import numpy as np
import matplotlib.pyplot as plt

from os import getenv
from pathlib import Path
from dotenv import load_dotenv
from sklearn.cluster import AgglomerativeClustering, KMeans
from ISLP.cluster import compute_linkage
from scipy.cluster.hierarchy import dendrogram, cut_tree, linkage
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
```
## EXERCISE 9

## Hierarchical clustering:
I firstly performed hierarchical clustering in order to assess what is the best way to cluster state crime rates:

*Figure 1: Dendogram*
![dendogram1](IMAGES/dendogram.png)

From Figure 1 I can therefore analyse that two groups or clusters merge very early (at nearly 300 height which is the
total dataset). The left cluster merges around height 100 and the right cluster merges around height 150. Because they 
merge so early there is high dissimilarity between the two clusters which is what we want to cluster the data. 
The left cluster merges at low heights so they have similar values for their variables. This cluster contains mainly 
southern and western states which share high-crime profiles. The right cluster includes the rest of the states which 
merge before the other one, and they have lower-crime rates.

In order to obtain three different clusters, the height needed for this specific dataset is 102.86, and the resulting 
dendogram would be:
*Figure 2: Cut dendogram for 3 clusters*
![cut](IMAGES/cut_dendogram.png)

## Dendogram after scaling to std of 1
*Figure 3: dendogram with scaled variables*
![scaled](IMAGES/scaled.png)

From Figure 3 we can observe that scaling variables changes the clustering structure because all variables now 
contribute equally to the Euclidean distance. Now the merges happen at lower values (as it is now in standard deviations
). Two large clusters form at height 6, then at 4.4 we have another merge from two subclusters in the left (orange and 
green) and another merge from the two subclusters to the right (red and purple).

## Implications of scaling
*Figure 4: variances*
```text
┌───────────┬─────────────┬────────────┬───────────┐
│ Murder    ┆ Assault     ┆ UrbanPop   ┆ Rape      │
│ ---       ┆ ---         ┆ ---        ┆ ---       │
│ f64       ┆ f64         ┆ f64        ┆ f64       │
╞═══════════╪═════════════╪════════════╪═══════════╡
│ 18.970465 ┆ 6945.165714 ┆ 209.518776 ┆ 87.729159 │
└───────────┴─────────────┴────────────┴───────────┘
```

Scaling variables has a substantial effect on hierarchical clustering. Before scaling, variables with higher variance 
dominated the clustering, such as Assault which has a significantly larger variance than the rest of variables.
As a result, the unscaled dendogram grouped based on these variables. After scaling, every 
variable contribute equally, this produces a much more balanced clustering structure at much lower values. Thus, 
variables should be scaled before computing clustering, especially when Euclidean distance is used. 

## EXERCISE 10

## Create simulated dataset
For this exercise I was asked to generate a dataset with three classes: one class centered at 0, another one centered at
3 in all 50 variables and another one centered at -3 in all 50 variables.

## PCA
*Figure 5: PCA results*
```text
    Explained Variance (λ)
0                44.175091
1                 0.500530
2                 0.432532
3                 0.386517
4                 0.370168
5                 0.349033
6                 0.344256
7                 0.331683
.
.
.
49                0.001988
```
From the explained variance for all variables we can observe that we can explain the dataset with a single first 
component, we do not need the whole matrix with the high number of variables. The structure of the dataset is 
1-dimensional, PC1 captures all separation between the three classes. The plots produced in Figure 6 further showcase 
this.

*Figure 6: plots for PCA*
![plot_pca](IMAGES/scree_and_cummulative.png)

## K-Means clustering
### K = 3
```text
==============================
💠 K-Means with K = 3
==============================
Cluster      0   1   2
True Class            
0            0   0  20
1            0  20   0
2           20   0   0
```
![k3](IMAGES/kmeans_3.png)
As we can see, K-means with K=3 perfectly separates the three artificially created classes which makes sense as the 
three classes are very much separated by default.

### K = 2
```text
==============================
💠 K-Means with K = 2
==============================
Cluster      0   1
True Class        
0           20   0
1            0  20
2           20   0
```
![k2](IMAGES/kmeans_2.png)

For K = 2 the model groups the center and left-most cluster together into one class, which may mean that the left class 
is more similar to the center cluster than the right one.

### K = 4
```text
==============================
💠 K-Means with K = 4
==============================
Cluster      0   1  2   3
True Class               
0           20   0  0   0
1            0   0  9  11
2            0  20  0   0
```
![k4](IMAGES/kmeans_4.png)

For K = 4, the model divides the right class intp two sub-clusters. 

From these three K-Means fittings we can infer that the right class has the highest variance (probably because of the 
outlier with PC2 close to -2.5)

## K = 3 on raw data
```text
K = 3 on RAW data:
Cluster      0   1   2
True Class            
0            0   0  20
1            0  20   0
2           20   0   0
```
![raw_vs_fitted](IMAGES/kmeans_raw_vs_pca.png)

From running K-means, K= 3 on raw data rather than using only the first two main components we can observe the same 
results. This is because of how we created the clearly separated classes, but this may not give the same results for 
the majority of other datasets in which classes are not so separated. 

## KMeans K = 3 with scaled standard deviation to 1
```text
Cluster      0   1   2
True Class            
0            0   0  20
1            0  20   0
2           20   0   0
```

![scaled_k](IMAGES/kmeans_scaled.png)

As previously seen with raw data, scaling the data to a standard deviation of 1 also does not change how well the model
clusters each class.

# Neural Networks
## Libraries used:
```python
import os
import polars as pl
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random

from os import getenv
from pathlib import Path
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
```

## EXERCISE 7
For this exercise I am going to go through the default dataset which contains information about people who have defaulted
(or not) on their credit card. I am going to make assumptions of the data by creating a neural network with a single 
hidden layer of 10 units.

## Prepare data:
I separated the response from the explanatory variables, and then I performed a train/test split (30% test) to finally 
scale all variables to have a mean of 0 and a standard deviation of 1 so they contribute equally and their variance does
not drive the results.

Then, I transformed the data into torch tensors in order to work with PyTorch to create our NN. Then I created the NN 
class with one hidden layer, 10 units, and dropout regularization

```python
    def __init__(self):
        super(NeuralNetwork, self).__init__()
        # Define a single hidden layer with 10 units
        self.hidden_layer = nn.Linear(3, 10)  # 3 features to 10 hidden units
        self.dropout = nn.Dropout(p=0.2)  # Dropout regularization
        self.output_layer = nn.Linear(10, 1)  # 10 hidden units to 1 output unit (binary classification)
        self.sigmoid = nn.Sigmoid()  # Sigmoid activation for binary classification
```

## Model initialization
After, I initialized the model using a Binary Cross-Entropy loss function because it is similar to cross-entropy loss 
but designed specifically for binary classification tasks (as this one). Then I decided to use the Adam optimizer due to 
fast learning rates, better stability and requiring less hyperparameter tuning.

## Training model
Then I proceeded to train the model for 50 epochs with the following results:
```text
Epoch [10/50], Loss: 0.6393
Validation Loss at Epoch [10/50]: 0.6356
Epoch [20/50], Loss: 0.6133
Validation Loss at Epoch [20/50]: 0.6102
Epoch [30/50], Loss: 0.5887
Validation Loss at Epoch [30/50]: 0.5857
Epoch [40/50], Loss: 0.5655
Validation Loss at Epoch [40/50]: 0.5644
Epoch [50/50], Loss: 0.5453
Validation Loss at Epoch [50/50]: 0.5428
```

From this we can see that the training and validation losses are decreasing, indicating some learning and improvement of 
performance. However, it is doing so slowly not even improving by 10% in 50 epochs. There is a small difference between 
training and validation loss which suggest that the model is not overfitting and generalizing well to unseen data.

If I use 150 epochs to train it I get the following results at the last epoch: 
```text
Epoch [150/150], Loss: 0.3876
Validation Loss at Epoch [150/150]: 0.3842
```
This shows that the model is learning the patterns really well and still not overfitting as the validation and training
losses stilla re very similar.

## Model evaluation
I evaluated the accuracy of the model using the accuracy_score function in sklearn library that compares predictions 
with true labels. I got that the model has obtained an accuracy of 96.97% which means this is an almost perfect model 
for predicting default on credit cards.

## Comparison to logistic model
Then I coded a logistic regression to compare our new deep learning model with it. The result for this model was an 
accuracy of 97.5%, which is slightly higher than the NN. This model is more simple, less opaque and needs less training
and if it gives slightly better performance it might be a better choice of model for this dataset.

*Figure 1: Logistic Regression vs NN*
![logvsNN](IMAGES/log_vs_NN.png)

# Recurrent Neural Networks (RNN)

## Libraries used:
```python
import torch
import torch.nn as nn
import numpy as np
import pandas as pd

from ISLP import load_data
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import r2_score
```

## EXERCISE 12
In this exercise I will go through the NYE dataset which contains sequential information about the Dow Jones Industrial
Average which is a financial metric used to measure the performance of a stock market in the U.S. I will use a Recursive
Neural Network in order to predict the percentage change in the value of the index over a period of time.

## Preprocessing
For preprocessing, I *one_hot encoded* the categorical variable day_of_week and scaled all variables. Then I put 
together the preprocessed variables into one variable and converted it into PyTorch tensors in order to code the RNN.

## Initialization of RNN
```python
class RNNModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(RNNModel, self).__init__()
        self.rnn = nn.RNN(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)  # Output layer

    def forward(self, x):
        rnn_out, _ = self.rnn(x)  # Forward pass through the RNN layer
        out = self.fc(rnn_out[:, -1, :])  # Take the last output (for time series)
        return out
```
This is the class I created for the RNN I am going to use for this exercise. The model consists of two layers: one that 
processes the sequential data and the other one that produces the final prediction. Then I split into train and test set 
to check validation vs training loss. Finally, I proceeded to define the actual model with the loss and optimization 
functions:

```python
model = RNNModel(input_size, hidden_size, output_size)
criterion = nn.MSELoss()  # Mean Squared Error for regression
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
```
To calculate the loss I used the MSE because we are dealing with a regression problem, where we are predicting a 
continuous numerical variable. Then I used the Adam optimizer because of its stability and lesser requirements for 
hyperparameter tuning. 

## Training
Then I proceeded to train the model in 100 epochs with the following results:
```text
Epoch [10/100], Training Loss: 0.0023, Validation Loss: 0.0019
Epoch [20/100], Training Loss: 0.0003, Validation Loss: 0.0004
Epoch [30/100], Training Loss: 0.0004, Validation Loss: 0.0004
Epoch [40/100], Training Loss: 0.0000, Validation Loss: 0.0000
Epoch [50/100], Training Loss: 0.0000, Validation Loss: 0.0001
Epoch [60/100], Training Loss: 0.0000, Validation Loss: 0.0000
Epoch [70/100], Training Loss: 0.0000, Validation Loss: 0.0000
Epoch [80/100], Training Loss: 0.0000, Validation Loss: 0.0000
Epoch [90/100], Training Loss: 0.0000, Validation Loss: 0.0000
Epoch [100/100], Training Loss: 0.0000, Validation Loss: 0.0000
```
From these epochs we can see that the model is achieving very low training and validation losses from teh beginning. 
Which may mean that it is overfitting to the training data, learning the specific patterns of the dataset rather than 
generalizing, as the validation data may not really be unseen data. Although the model appears to be performing 
perfectly, this could indicate that it is not really learning market behavior, which is unpredictable.

## Model evaluation
Calculating the R squared I got the following results:

Training R²: 0.9309

Validation R²: 0.9296

This, in theory, means that the model explains 98.96% of the market's variation. However, this R² is not adjusted (as
the model has quite a few variables) and it might be biased. 

*Figure 1: training and validation loss over epochs*
![epoch_val](IMAGES/epocheval.png)

From Figure 1 we can see that as epochs increase loss decreases, so the model learns pretty fast.

## EXERCISE 13
In this exercise I am going to use the IMDb data on sentiment analysis for movie reviews to create a RNN with 32 and 64 
units in each of the two hidden layers with and without 30% dropout regularization.

## Loading and preprocessing
I firstly loaded the IMDb dataset and created a simple data module to simplify the data loading process by encapsulation
.

## Model class
```python
    def __init__(self, input_size, hidden_units=16, dropout=0.0):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_size, hidden_units),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_units, hidden_units),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_units, 1),
        )
```
With this class we define a fully connected neural network for binary classification (positive/negative review). This 
model has a linear layer for the input and then two hidden layers, both with ReLu activation and Dropout. Then I created
a training function to specify hyperparameters whilst training as we were asked, said hyperparameters are the units of 
each hidden layer and the dropout rate.

## Results
### 32 units, 0 dropout
```text
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃        Test metric        ┃       DataLoader 0        ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│       test_accuracy       │    0.8577200174331665     │
│         test_loss         │     1.169896125793457     │
└───────────────────────────┴───────────────────────────┘
Test Accuracy = 0.8577
```

### 64 units, 0 dropout
```text
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃        Test metric        ┃       DataLoader 0        ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│       test_accuracy       │    0.8577200174331665     │
│         test_loss         │    1.5245200395584106     │
└───────────────────────────┴───────────────────────────┘
Test Accuracy = 0.8577
```

### 32 units, 30% dropout
```text
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃        Test metric        ┃       DataLoader 0        ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│       test_accuracy       │    0.8661199808120728     │
│         test_loss         │    1.0517739057540894     │
└───────────────────────────┴───────────────────────────┘
Test Accuracy = 0.8661
```

### 64 units, 30% dropout
```text
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃        Test metric        ┃       DataLoader 0        ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│       test_accuracy       │    0.8650000095367432     │
│         test_loss         │    1.0101348161697388     │
└───────────────────────────┴───────────────────────────┘
Test Accuracy = 0.8650
```

The results are very similar as they vary between 85 and 86 % test accuracy which is a good indicator that we have a 
good model. A dropout of 30% increases accuracy by 1% but having more units does not necessarily increase accuracy as
either with dropout or without it, accuracy is not increased by adding double units, so we can refrain from doing it 
for this model as it takes longer to train and test a model with 64 units and if it does not improve accuracy then it is
not a good design choice to take. The best performing model is the 32 units with 30% dropout.

*Figure 1: training results*
![RNN](IMAGES/training_results.png)

Graphically we can also see that the test accuracy for all models is pretty much similar.