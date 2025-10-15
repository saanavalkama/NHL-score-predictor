import pandas as pd
import numpy as np
import re
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

if __name__ == "__main__":

    #read the original csf file into df
    original_df = pd.read_csv("games (2).csv")
    #deal with - values in xGF% column
    original_df['xGF%'] = original_df['xGF%'].replace('-', np.nan)
    original_df['xGF%'] = pd.to_numeric(original_df['xGF%'], errors='coerce')
    
    #create df with selected columns
    new_df = original_df[['Game','Team','GF','GA','CF%','xGF%','SCF%','SV%','PDO']].copy()
    
    #add Home/Away column based on info in Game column
    team_name_mapping = {
        'Bruins' : 'Boston Bruins',
        'Sabres' : 'Buffalo Sabres',
        'Red Wings' : 'Detroit Red Wings',
        'Panthers' : 'Florida Panthers',
        'Canadiens' : 'Montreal Canadiens',
        'Senators': 'Ottawa Senators',
        'Lightning': 'Tampa Bay Lightning',
        'Maple Leafs': 'Toronto Maple Leafs',
        'Hurricanes' : 'Carolina Hurricanes',
        'Blue Jackets' : 'Columbus Blue Jackets',
        'Devils' : 'New Jersey Devils',
        'Islanders' : 'New York Islanders',
        'Rangers' : 'New York Rangers',
        'Flyers' : 'Philadelphia Flyers',
        'Penguins': 'Pittsburgh Penguins',
        'Capitals' : 'Washington Capitals',
        'Utah HC' : 'Utah Hockey Club',
        'Blackhawks' : 'Chicago Blackhawks',
        'Avalanche' : 'Colorado Avalanche',
        'Stars' : 'Dallas Stars',
        'Wild' : 'Minnesota Wild',
        'Predators' : 'Nashville Predators',
        'Blues' : 'St Louis Blues',
        'Jets' : 'Winnipeg Jets',
        'Ducks' : 'Anaheim Ducks',
        'Flames' : 'Calgary Flames',
        'Oilers' : 'Edmonton Oilers',
        'Kings': 'Los Angeles Kings',
        'Sharks' : 'San Jose Sharks',
        'Kraken' : 'Seattle Kraken',
        'Canucks' : 'Vancouver Canucks',
        'Golden Knights' : 'Vegas Golden Knights'
    }

    team_pattern = re.compile(r"\d{4}-\d{2}-\d{2} - (.+?) \d+, (.+?) \d+")

    # Function to extract home and away team names using regex
    def extract_teams(game_str):
        match = team_pattern.search(game_str)
        if match:
            away_team = match.group(1).strip()  
            home_team = match.group(2).strip()  
            return home_team, away_team
        return None, None

    # Function to determine if the team is home or away
    def label_home_away(row):
        home_team, away_team = extract_teams(row['Game'])
    
        # Normalize both home and away team names using the mapping dictionary
        home_team = team_name_mapping.get(home_team, home_team)
        away_team = team_name_mapping.get(away_team, away_team)
    
        # Compare the current team in the 'Team' column with home and away teams
        if row['Team'] == home_team:
            return 'Home'
        elif row['Team'] == away_team:
            return 'Away'
        else:
            return 'Unknown'  # If no match is found

    new_df.loc[:, 'Home/Away'] = new_df.apply(label_home_away, axis=1)
    
    
    # Convert percentage columns to decimal form
    percentage_columns = ['CF%', 'xGF%', 'SCF%', 'SV%']
    new_df.loc[:, percentage_columns] = new_df[percentage_columns] / 100
    
    #combine home and away stats into one row
    # Iterate through the DataFrame two rows at a time (home and away)
    combined_data = []

    for game in new_df['Game'].unique():  # Ensure each game is processed individually
        game_data = new_df[new_df['Game'] == game]
    
        home_row = game_data[game_data['Home/Away'] == 'Home'].iloc[0]
        away_row = game_data[game_data['Home/Away'] == 'Away'].iloc[0]
    
        combined_row = {
            'Game': home_row['Game'],
            'Home Team': home_row['Team'],
            'Home GF': home_row['GF'],
            'Home GA': home_row['GA'],
            'Home xGF%': home_row['xGF%'],
            'Home SCF%': home_row['SCF%'],
            'Home CF%': home_row['CF%'],
            'Home SV%': home_row['SV%'],
            'Home PDO':home_row['PDO'],
            'Away Team': away_row['Team'],
            'Away GF': away_row['GF'],
            'Away GA': away_row['GA'],
            'Away xGF%': away_row['xGF%'],
            'Away SCF%': away_row['SCF%'],
            'Away CF%': away_row['CF%'],
            'Away SV%': away_row['SV%'],
            'Away PDO': away_row['PDO']
        }
    
        combined_data.append(combined_row)

    # Create a new DataFrame with the combined data
    game_df = pd.DataFrame(combined_data)
    
    #add result column
    game_df['Result'] = game_df.apply(lambda row: 1 if row['Home GF'] > row['Away GF'] else 0, axis=1)

    #add date column obtained from Game column, drop Game
    game_df['Date'] = game_df['Game'].str.split(' - ').str[0]
    game_df['Date'] = pd.to_datetime(game_df['Date'])
    game_df.drop('Game', axis=1, inplace=True)
    game_df = game_df[['Date'] + [col for col in game_df.columns if col != 'Date']]

    #sort based on date and home team
    game_df = game_df.sort_values(by=['Date', 'Home Team'])

    #merge this df with another df which contains game status (Regulation=NAN,OT,SO)
    #read csv file, and modify column names to match game_df, sort it also same way
    df1 = pd.read_csv('statusGames.csv')
    df1.rename(columns={'Unnamed: 6': 'Status', 'Home': 'Home Team', 'Visitor': 'Away Team'}, inplace=True)
    df1 = df1[['Date','Home Team','Away Team','Status']]
    df1['Home Team'] = df1['Home Team'].replace({'St. Louis Blues': 'St Louis Blues'})
    df1['Away Team'] = df1['Away Team'].replace({'St. Louis Blues': 'St Louis Blues'})
    df1['Date'] = pd.to_datetime(df1['Date'])
    df1 = df1.sort_values(by=['Date', 'Home Team'])

    #merge
    game_df = pd.merge(game_df, df1, on=['Date', 'Home Team', 'Away Team'], how='inner')

    #add PPG columns and initialize with values None
    game_df['Home PPG Trend'] = None
    game_df['Away PPG Trend'] = None 
        
    #Calculate trends
    #def for calculating trend for a single team 
    def calculate_five_game_trend(game_df, team, date):
        
        recent_games = game_df[((game_df['Home Team'] == team) | (game_df['Away Team'] == team)) & (game_df['Date'] < date)]
            
        gf_sum, ga_sum, xgf_sum, scf_sum, cf_sum, sv_sum, point_sum, pdo_sum = 0, 0, 0, 0, 0, 0, 0, 0
        num_games = len(recent_games)

        for _, game in recent_games.iterrows():
            if game['Home Team'] == team:
                gf_sum += game['Home GF']
                ga_sum += game['Home GA']
                xgf_sum += game['Home xGF%']
                scf_sum += game['Home SCF%']
                cf_sum += game['Home CF%']
                sv_sum += game['Home SV%']
                pdo_sum += game['Home PDO']
                if game['Result'] == 1:
                    point_sum += 2

            elif game['Away Team'] == team:
                gf_sum += game['Away GF']
                ga_sum += game['Away GA']
                xgf_sum += game['Away xGF%']
                scf_sum += game['Away SCF%']
                cf_sum += game['Away CF%']
                sv_sum += game['Away SV%']
                pdo_sum += game['Away PDO']
                if game['Result'] == 0:
                    point_sum += 2
            
            if game['Status'] in ['OT', 'SO']:
                if game['Home Team'] == team and game['Result'] == 0:
                    point_sum += 1  
                elif game['Away Team'] == team and game['Result'] == 1:
                    point_sum += 1

        #Calculate the averages (divide by number of games, handle divide by zero)
        if num_games > 0:
            avg_gf = gf_sum / num_games
            avg_ga = ga_sum / num_games
            avg_xgf = xgf_sum / num_games
            avg_scf = scf_sum / num_games
            avg_cf = cf_sum / num_games
            avg_sv = sv_sum / num_games
            avg_points = point_sum / num_games
            avg_pdo = pdo_sum / num_games
        else:
            avg_gf,avg_ga, avg_xgf,avg_scf,avg_cf,avg_sv, pdo_sum, avg_points = 0, 0, 0, 0, 0, 0, 0, 0

        return [avg_gf,avg_ga,avg_xgf,avg_scf,avg_cf,avg_sv, pdo_sum, avg_points]

    #iterate over every single row in game_df and calculate trends for both teams
    for index, row in game_df.iterrows():
        
        home_team = row['Home Team']
        away_team = row['Away Team']
        game_date = row['Date']

        home_team_trend = calculate_five_game_trend(game_df, home_team, game_date)
        away_team_trend = calculate_five_game_trend(game_df,away_team,game_date)

        game_df.at[index, 'Home GF Trend'] = home_team_trend[0]
        game_df.at[index, 'Home GA Trend'] = home_team_trend[1]
        game_df.at[index, 'Home xGF% Trend'] = home_team_trend[2]
        game_df.at[index, 'Home SCF% Trend'] = home_team_trend[3]
        game_df.at[index, 'Home CF% Trend'] = home_team_trend[4]
        game_df.at[index, 'Home SV% Trend'] = home_team_trend[5]
        game_df.at[index, 'Home PPG Trend'] = home_team_trend[7]
        game_df.at[index, 'Home PDO Trend'] = home_team_trend[6]

        game_df.at[index, 'Away GF Trend'] = away_team_trend[0]
        game_df.at[index, 'Away GA Trend'] = away_team_trend[1]
        game_df.at[index, 'Away xGF% Trend'] = away_team_trend[2]
        game_df.at[index, 'Away SCF% Trend'] = away_team_trend[3]
        game_df.at[index, 'Away CF% Trend'] = away_team_trend[4]
        game_df.at[index, 'Away SV% Trend'] = away_team_trend[5]
        game_df.at[index, 'Away PPG Trend'] = away_team_trend[7]
        game_df.at[index, 'Away PDO Trend'] = away_team_trend[6]

    #extract columns to create trend_df
    trend_columns = ['Date','Home Team', 'Away Team', 'Home GF Trend','Home GA Trend','Home xGF% Trend',
                 'Home SCF% Trend', 'Home CF% Trend', 'Home SV% Trend', 'Home PPG Trend', 'Home PDO Trend',
                 'Away GF Trend', 'Away GA Trend', 'Away xGF% Trend', 
                 'Away SCF% Trend', 'Away CF% Trend', 'Away SV% Trend','Away PPG Trend','Away PDO Trend','Result'
                 ]
    trend_df = game_df[trend_columns].copy()
    
    #drop columns that have missing trends
    home_trend_columns = ['Home GF Trend', 'Home GA Trend', 'Home xGF% Trend', 
                      'Home SCF% Trend', 'Home CF% Trend', 'Home SV% Trend', 'Home PDO Trend' 
                    ]

    away_trend_columns = ['Away GF Trend', 'Away GA Trend', 'Away xGF% Trend', 
                      'Away SCF% Trend', 'Away CF% Trend', 'Away SV% Trend', 'Away PDO Trend'
                      ]

    trend_df = trend_df[~((trend_df[home_trend_columns] == 0.0).all(axis=1) | trend_df[home_trend_columns].isna().all(axis=1))]
    trend_df = trend_df[~((trend_df[away_trend_columns] == 0.0).all(axis=1) | trend_df[away_trend_columns].isna().all(axis=1))]

    trend_df['Home PPG Trend'] = trend_df['Home PPG Trend'].astype(float)
    trend_df['Away PPG Trend'] = trend_df['Away PPG Trend'].astype(float)
    
    trend_df.drop(columns=['Date','Home Team','Away Team'],inplace=True)

    trend_difference_df = trend_df.copy()  # Make a copy of the original DataFrame
    trend_difference_df['GF Trend Difference'] = trend_difference_df['Home GF Trend'] - trend_difference_df['Away GF Trend']
    trend_difference_df['GA Trend Difference'] = trend_difference_df['Home GA Trend'] - trend_difference_df['Away GA Trend']
    trend_difference_df['xGF% Trend Difference'] = trend_difference_df['Home xGF% Trend'] - trend_difference_df['Away xGF% Trend']
    trend_difference_df['SCF% Trend Difference'] = trend_difference_df['Home SCF% Trend'] - trend_difference_df['Away SCF% Trend']
    trend_difference_df['CF% Trend Difference'] = trend_difference_df['Home CF% Trend'] - trend_difference_df['Away CF% Trend']
    trend_difference_df['SV% Trend Difference'] = trend_difference_df['Home SV% Trend'] - trend_difference_df['Away SV% Trend']
    
    trend_difference_df = trend_difference_df.drop(columns=[ 'Home GF Trend','Home GA Trend','Home xGF% Trend',
                 'Home SCF% Trend', 'Home CF% Trend', 'Home SV% Trend', 'Home PPG Trend',
                 'Away GF Trend', 'Away GA Trend', 'Away xGF% Trend', 
                 'Away SCF% Trend', 'Away CF% Trend', 'Away SV% Trend','Away PPG Trend', 'Home PDO Trend','Away PDO Trend'])
    
    trend_difference_df.to_csv('fuckme')

    X = trend_difference_df.drop(columns='Result')
    y = trend_difference_df['Result']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=72)

    '''model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print(f'Accuracy: {accuracy_score(y_test, y_pred)}')
    print(confusion_matrix(y_test, y_pred))

    importances = model.feature_importances_
    feature_names = X.columns
    feature_importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
    print(feature_importance_df.sort_values(by='Importance', ascending=False))
    #ACCURACY:0,53
    #ACCURACY:0.54
    '''

    '''svm_model = SVC(C=10, gamma=1, kernel='rbf')  
    svm_model.fit(X_train, y_train)
    y_pred = svm_model.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Classification Report:\n", classification_report(y_test, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    #ACCURACY: 0,5
    #ACCURACY: 0.6
    '''

    
    gb_classifier = GradientBoostingClassifier()
    gb_classifier.fit(X_train, y_train)
    y_pred = gb_classifier.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f'Accuracy: {accuracy:.4f}')
    print(classification_report(y_test, y_pred))
    #ACCURACY: 0.65
    #0.58    

    '''
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    knn = KNeighborsClassifier(n_neighbors=5)  # You can experiment with different values of k
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Classification Report:\n", classification_report(y_test, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    #ACCURACY: 0,42
    #ACCURACY: 0.53
    '''

    '''
    dt_model = DecisionTreeClassifier(random_state=42)
    dt_model.fit(X_train, y_train)
    y_pred = dt_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    print(f"Accuracy: {accuracy}")
    print(report)
    #ACCURACY:0,53
    #ACC: 0.55
    '''

    '''
    xgb_model = XGBClassifier(eval_metric='logloss')
    xgb_model.fit(X_train, y_train)
    y_pred = xgb_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(accuracy)
    #0,423
    '''



    

    





    



