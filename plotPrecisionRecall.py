import pandas as pd
import matplotlib.pyplot as plt
import cv2 as cv


def calcFAR():
    df = pd.read_csv('C:\\Users\\USER\\Desktop\\outResults\\realTime\\realTimeScoring.csv')

    df = df.sort_values(by=['dateTime']).reset_index(drop=True)

    df['Tag'] = df['Tag'].fillna(0)

    df['Tag'] = df['Tag'].astype('bool')
    df['Is Novelty (ended)'] = df['Is Novelty (ended)'].astype('bool')

    df['TP'] = (df['Is Novelty (ended)'] & df['Tag']).astype(int)
    df['FP'] = (df['Is Novelty (ended)'] & ~df['Tag']).astype(int)
    df['FN'] = (~df['Is Novelty (ended)'] & df['Tag']).astype(int)
    df['TN'] = (~df['Is Novelty (ended)'] & ~df['Tag']).astype(int)

    minPeriods = 10
    df['1'] = 1
    df['winSize'] = df['1'].rolling(win, min_periods=minPeriods).sum()

    df['Rollin Sum FP'] = df['FP'].rolling(win, min_periods=minPeriods).sum()

    df['False Alarm Rate'] = df['Rollin Sum FP'] / df['winSize']  # this is not the precision, but the rate of the false alarms per window size: how many false alrams occured in window size

    df['cumsum TP'] = df['TP'].cumsum()
    df['cumsum FN'] = df['FN'].cumsum()

    df['Recall'] = df['cumsum TP'] / (df['cumsum TP'] + df['cumsum FN'])

    # labelSTR = '{:.2f}'.format(FARprob)
    # ax = df['False Alarm Rate'].plot(label=labelSTR)
    ax = df['False Alarm Rate'].plot()
    lineColor = ax.get_lines()[-1].get_color()
    # df['Recall'].plot(label='_nolegend_', color=lineColor, linestyle='-.')

    FNind = df.iloc[df['FN'].values == 1].index
    plt.scatter(FNind, [0.95] * len(FNind), label='FN anomalies', color='r', alpha=0.5)

    TPind = df.iloc[df['TP'].values == 1].index
    plt.scatter(TPind, [1] * len(TPind), label='TP anomalies', color='g', alpha=0.5)


win = 100
print('The false alarm rate (FAR) in the plot this is not the precision, but the rate of the false alarms per window '
      'size: how many false alrams occured in window size')
print('Win size = ', '{:.0f}'.format(win))

calcFAR()


plt.grid()
# plt.legend(title='FAR threshold', loc='upper left')
plt.legend(loc='center left')
plt.title('False Alarm Rate / Cumulative Recall')
plt.xlabel('Event')
plt.ylabel('Percent')
plt.tight_layout()

plt.show()
