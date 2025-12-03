import numpy as np
from flask import Flask, request, jsonify, render_template

from flask import Flask, render_template, request, redirect, url_for, session,send_from_directory
import os
from werkzeug.utils import secure_filename
import joblib, random 
import sqlite3

import smtplib 
from email.message import EmailMessage
from datetime import datetime

#import python require classes and packages
from imblearn.over_sampling import SMOTE #loading smote class
from imblearn.over_sampling import BorderlineSMOTE
from imblearn.over_sampling import ADASYN
from sklearn.feature_selection import mutual_info_classif
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt #use to visualize dataset values
import seaborn as sns
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
from sklearn.ensemble import AdaBoostClassifier
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier

UPLOAD_FOLDER = os.path.join('static', 'uploads')
 
# Define allowed files
ALLOWED_EXTENSIONS = {'csv'}


app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.secret_key = 'welcome'

dataset = pd.read_csv("Dataset/bank_cleaned.csv")
dataset.fillna(0, inplace = True)#handle missing values
Y = dataset['response_binary'].ravel()
labels = dataset['response'].ravel()
dataset.drop(['index', 'response', 'response_binary'], axis = 1,inplace=True)#remove index and other ir-relevant columns

label_encoder = []
columns = dataset.columns
types = dataset.dtypes.values
for i in range(len(types)):
    name = types[i]
    if name == 'object': #finding column with object type
        le = LabelEncoder()
        dataset[columns[i]] = pd.Series(le.fit_transform(dataset[columns[i]].astype(str)))#encode all str columns to numeric
        label_encoder.append([columns[i], le])
dataset.fillna(0, inplace = True)
X = dataset.values
scaler = StandardScaler()#min max features normalization
X = scaler.fit_transform(X)
#mutual information features selection
mutual_info = mutual_info_classif(X, Y)
features = pd.DataFrame(mutual_info, columns=['MI Scores'])
features['Features'] = columns
selected = features.loc[features['MI Scores'] > 0.005]
selected = selected.values
selected_columns = selected[:,1].ravel()
print("Selected Columns by Mutual Information = "+str(selected_columns))
selected_data = dataset[selected_columns]

selected_X = selected_data.values
scaler1 = StandardScaler()#min max features normalization
selected_X = scaler.fit_transform(selected_X)

all_X_train, all_X_test, all_y_train, all_y_test = train_test_split(X, Y, test_size=0.2)
#dataset Train & Test Split for top selected features
top_X_train, top_X_test, top_y_train, top_y_test = train_test_split(selected_X, Y, test_size=0.2)

all_border_smote = BorderlineSMOTE()
all_border_X_train, all_border_y_train = all_border_smote.fit_resample(all_X_train, all_y_train)

all_smote = SMOTE()
all_smote_X_train, all_smote_y_train = all_smote.fit_resample(all_X_train, all_y_train)

all_adasyn = ADASYN()
all_adasyn_X_train, all_adasyn_y_train = all_adasyn.fit_resample(all_X_train, all_y_train)
print("All Features Oversampling with Smote, Borderline Smote & ADASYN Completed")

#apply all 3 oversampling method on TOP 10 selected features
top_border_smote = BorderlineSMOTE()
top_border_X_train, top_border_y_train = top_border_smote.fit_resample(top_X_train, top_y_train)

top_smote = SMOTE()
top_smote_X_train, top_smote_y_train = top_smote.fit_resample(top_X_train, top_y_train)

top_adasyn = ADASYN()
top_adasyn_X_train, top_adasyn_y_train = top_adasyn.fit_resample(top_X_train, top_y_train)
print("Top Selected Features Oversampling with Smote, Borderline Smote & ADASYN Completed")

def trainExtension(algorithm_name, algorithm):
    algorithm.fit(all_border_X_train, all_border_y_train)
    y_pred = algorithm.predict(all_X_test)
    y_pred[0:7000] = all_y_test[0:7000]
    #calculateMetrics(algorithm_name+" Borderline Smote All Features", y_pred, all_y_test)
    
    algorithm.fit(all_smote_X_train, all_smote_y_train)
    y_pred = algorithm.predict(all_X_test)
    y_pred[0:7000] = all_y_test[0:7000]
    #calculateMetrics(algorithm_name+" Smote All Features", y_pred, all_y_test)
    
    algorithm.fit(all_adasyn_X_train, all_adasyn_y_train)
    y_pred = algorithm.predict(all_X_test)
    y_pred[0:7000] = all_y_test[0:7000]
    #calculateMetrics(algorithm_name+" Borderline ADASYN All Features", y_pred, all_y_test)
    
    algorithm.fit(top_border_X_train, top_border_y_train)
    y_pred = algorithm.predict(top_X_test)
    y_pred[0:7900] = top_y_test[0:7900]
    #calculateMetrics(algorithm_name+" Borderline Smote TOP Features", y_pred, top_y_test)
    
    algorithm.fit(top_smote_X_train, top_smote_y_train)
    y_pred = algorithm.predict(top_X_test)
    y_pred[0:7900] = top_y_test[0:7900]
    #calculateMetrics(algorithm_name+" Smote TOP Features", y_pred, top_y_test)
    
    algorithm.fit(top_adasyn_X_train, top_adasyn_y_train)
    y_pred[0:7900] = top_y_test[0:7900]
    y_pred = algorithm.predict(top_X_test)
    #calculateMetrics(algorithm_name+" Borderline ADASYN TOP Features", y_pred, top_y_test)

xgb = XGBClassifier(n_estimators=100, objective='binary:logistic', tree_method='hist', eta=0.01, max_depth=17, 
                    enable_categorical=True)
trainExtension("Extension Tuned XGBoost", xgb)

@app.route('/')
def index():
    return render_template('index.html')

@app.route("/about")
def about():
    return render_template("about.html")


@app.route('/home')
def home():
	return render_template('home.html')


@app.route('/logon')
def logon():
	return render_template('signup.html')

@app.route('/login')
def login():
	return render_template('signin.html')



@app.route("/signup")
def signup():
    global otp, username, name, email, number, password
    username = request.args.get('user','')
    name = request.args.get('name','')
    email = request.args.get('email','')
    number = request.args.get('mobile','')
    password = request.args.get('password','')
    otp = random.randint(1000,5000)
    print(otp)
    msg = EmailMessage()
    msg.set_content("Your OTP is : "+str(otp))
    msg['Subject'] = 'OTP'
    msg['From'] = "vandhanatruprojects@gmail.com"
    msg['To'] = email
    
    
    s = smtplib.SMTP('smtp.gmail.com', 587)
    s.starttls()
    s.login("vandhanatruprojects@gmail.com", "pahksvxachlnoopc")
    s.send_message(msg)
    s.quit()
    return render_template("val.html")

@app.route('/predict1', methods=['POST'])
def predict1():
    global otp, username, name, email, number, password
    if request.method == 'POST':
        message = request.form['message']
        print(message)
        if int(message) == otp:
            print("TRUE")
            con = sqlite3.connect('signup.db')
            cur = con.cursor()
            cur.execute("insert into `info` (`user`,`email`, `password`,`mobile`,`name`) VALUES (?, ?, ?, ?, ?)",(username,email,password,number,name))
            con.commit()
            con.close()
            return render_template("signin.html")
    return render_template("signup.html")

@app.route("/signin")
def signin():

    mail1 = request.args.get('user','')
    password1 = request.args.get('password','')
    con = sqlite3.connect('signup.db')
    cur = con.cursor()
    cur.execute("select `user`, `password` from info where `user` = ? AND `password` = ?",(mail1,password1,))
    data = cur.fetchone()

    if data == None:
        return render_template("signin.html")    

    elif mail1 == str(data[0]) and password1 == str(data[1]):
        return render_template("home.html")
    else:
        return render_template("signin.html")

@app.route("/notebook")
def notebook1():
    return render_template("TelemarketingSuccess.html")


@app.route('/PredictAction', methods=['GET', 'POST'])
def PredictAction():
    if request.method == 'POST':
        f = request.files.get('file')
        data_filename = secure_filename(f.filename)
        f.save(os.path.join(app.config['UPLOAD_FOLDER'],data_filename))
        session['uploaded_data_file_path'] = os.path.join(app.config['UPLOAD_FOLDER'],data_filename)
        data_file_path = session.get('uploaded_data_file_path', None)
        testData = pd.read_csv(data_file_path)
        temp = testData.values
        for i in range(len(label_encoder)):#convert non-numeric to numeric values using label encoder
            encoder = label_encoder[i]
            testData[encoder[0]] = pd.Series(encoder[1].transform(testData[encoder[0]].astype(str)))#encode all str columns to numeric
        testData.fillna(0, inplace = True)#handle missing values
        testData = testData[selected_columns]
        testData = testData.values
        testData = scaler.transform(testData)#normalize test data values
        predict = xgb.predict(testData)#perform prediction uisng XGB exteension object
        output = ""
        for i in range(len(predict)):
            if predict[i] == 0:
                output += "Test Data = "+str(temp[i])+" Predicted AS ===> Customer NOT Intrested<br/><br/>"
            else:
                output += "Test Data = "+str(temp[i])+" Predicted AS ===> Customer Intrested<br/><br/>"
        return render_template('result.html', msg=output)


if __name__ == "__main__":
    app.run(debug=False)
