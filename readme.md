# TREE BASED METHODS
## Libraries used:
```python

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
*Figure 2: pruning curve*

![pruning](IMAGES/pruning_plot.png)

