🛍️ Customer Segmentation using K-Means

A web app that groups shoppers into five segments based on annual income and spending score, and suggests how to market to each one.

Live demo: https://customer-segmentationnn.streamlit.app/

![App screenshot](https://raw.githubusercontent.com/italayush63-tech/customer-segmentation/main/screenshot.png)

📖Problem statement

Sending the same offer to every customer wastes money. Segmentation groups similar customers so a business can target each group differently.

✨ Features

Check a customer: enter income and spending score to see the segment, a marketing idea and the customer's position on a chart.
Upload CSV: segment many customers at once and download the results.
Segments overview: customer count and average income and spending for each group.

📂How it works

Customer data is loaded and two features are selected: annual income and spending score.
A K-Means model with 5 clusters groups similar customers.
The trained model is saved with `joblib`.
The Streamlit app loads the model and predicts the segment for new input.
K-Means is an unsupervised algorithm. It assigns each point to the nearest cluster centre, then moves each centre to the average of its points, repeating until the groups settle.

Segment names

The app compares each cluster centre with the average customer and labels income and spending as High, Medium or Low.

Segment type	Marketing idea

High income, high spending	Premium products and VIP loyalty plan
High income, low spending	Personalised offers that show value
Low income, high spending	Deals, combos and reward points
Low income, low spending	Discounts and budget ranges
Any medium group	Seasonal offers

🛠️ Tech Stack

Purpose	Tool
Language	Python
Model	scikit-learn (K-Means)
Data handling	Pandas, NumPy
Charts	Plotly
Web app	Streamlit
Training	Google Colab
Project structure
```
customer-segmentation/
├── app.py
├── kmeans_model.pkl
├── customer_segments.csv
├── notebook.ipynb
├── requirements.txt
├── screenshot.png
└── README.md
```
Run locally
```bash
git clone https://github.com/italayush63-tech/customer-segmentation.git
cd customer-segmentation
pip install -r requirements.txt
streamlit run app.py
```
CSV format for upload
```csv
Annual Income,Spending Score
15,39
70,80
```
Income is in thousands of dollars; spending score is from 1 to 100.

Limitations

Only two features are used, so age and purchase history are ignored.
The number of clusters is fixed at 5.
Marketing ideas are simple rules, not learned from data.

🚀Future improvements

Add age and gender as features.
Compare K-Means with hierarchical clustering and DBSCAN.
Report the silhouette score to measure cluster quality.

👨‍💻Author

Ayush Ital, B.Tech IT student
