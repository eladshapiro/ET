import pandas as pd
import matplotlib.pyplot as plt

def histogramEventsPerDay(csv_file):
    # Read the CSV file into a DataFrame
    # csv_file = 'C:\\Users\\Omri-Einat\\Desktop\\annomaliesData.csv'  # Replace with the path to your CSV file
    df = pd.read_csv(csv_file)

    # Parse the 'dateTime' column as datetime
    df['dateTime'] = pd.to_datetime(df['dateTime'])

    # Extract date from the 'dateTime' column
    df['date'] = df['dateTime'].dt.date

    # Create a DataFrame with a date range covering all possible dates
    date_range = pd.date_range(start=df['date'].min(), end=df['date'].max(), freq='D').date
    date_counts = df['date'].value_counts().reindex(date_range, fill_value=0)

    # Create a list of x-axis labels with date and day of the week (abbreviated to three letters)
    date_labels = [f"{date} ({date.strftime('%a')})" for date in date_counts.index]

    # Plot a histogram with custom x-axis labels
    plt.figure(figsize=(10, 6))
    bars = plt.bar(range(len(date_counts)), date_counts.values)
    plt.xlabel('Date (Day of the Week)')
    plt.ylabel('Count')
    plt.title('Date Counts Histogram')

    # Set the x-axis ticks and labels
    plt.xticks(range(len(date_counts)), date_labels, rotation=90)

    # Add count labels above each bar
    for bar, count in zip(bars, date_counts.values):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, str(count), ha='center', va='bottom')

    plt.tight_layout()
    plt.show()