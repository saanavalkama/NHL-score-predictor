import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.tree import DecisionTreeClassifier



if __name__ == "__main__":

    df = pd.read_excel('NHL Season Data 2018-19.xlsx')
    df['Date'] = pd.to_datetime(df['Game'].str.extract(r'(\d{4}-\d{2}-\d{2})')[0])
    df = df.sort_values(by='Date', ascending=True)
    nan_rows_index = df[df.isna().any(axis=1)].index
    print(nan_rows_index)
     
    def calculate_trend(game_df, team, date):
        
        recent_games = game_df[((game_df['Home Team'] == team) | (game_df['Away Team'] == team)) & (game_df['Date'] < date)]
            
        cf_sum, sf_sum, gf_sum, xgf_sum, scf_sum, sh_sum, sv_sum, pdo_sum, point_sum = 0,0,0,0,0,0,0,0,0
        num_games = len(recent_games)

        for _, game in recent_games.iterrows():
            if game['Home Team'] == team:
                cf_sum += game['Home CF%']
                sf_sum += game['Home SF%']
                gf_sum += game['Home GF%']
                xgf_sum += game['Home xGF%']
                scf_sum += game['Home SCF%']
                sh_sum += game['Home SH%']
                sv_sum += game['Home SV%']
                pdo_sum += game['Home PDO']
                if game['Result'] == 1:
                    point_sum += 2

            elif game['Away Team'] == team:
                cf_sum += game['Away CF%']
                sf_sum += game['Away SF%']
                gf_sum += game['Away GF%']
                xgf_sum += game['Away xGF%']
                scf_sum += game['Away SCF%']
                sh_sum += game['Away SH%']
                sv_sum += game['Away SV%']
                pdo_sum += game['Away PDO']
                if game['Result'] == 0:
                    point_sum += 2
            
            if game['Status'] in ['OT', 'SO']:
                if game['Home Team'] == team and game['Result'] == 0:
                    point_sum += 1  
                elif game['Away Team'] == team and game['Result'] == 1:
                    point_sum += 1

        if num_games > 0:
            avg_cf = cf_sum / num_games
            avg_sf = sf_sum / num_games
            avg_gf = gf_sum / num_games
            avg_xgf = xgf_sum / num_games
            avg_scf = scf_sum / num_games
            avg_sh = sh_sum / num_games
            avg_sv = sv_sum / num_games
            avg_points = point_sum / num_games
            avg_pdo = pdo_sum / num_games
        else:
            avg_cf, avg_sf, avg_gf, avg_xgf, avg_scf, avg_sh, avg_sv, avg_pdo, avg_points = 0,0,0,0,0,0,0,0,0

        return [avg_cf, avg_sf, avg_gf, avg_xgf, avg_scf, avg_sh, avg_sv, avg_pdo, avg_points]
    
    for index, row in df.iterrows():
        
        home_team = row['Home Team']
        away_team = row['Away Team']
        game_date = row['Date']

        home_team_trend = calculate_trend(df, home_team, game_date)
        away_team_trend = calculate_trend(df,away_team,game_date)

        df.at[index, 'Home CF% Trend'] = home_team_trend[0]
        df.at[index, 'Home SF% Trend'] = home_team_trend[1]
        df.at[index, 'Home GF% Trend'] = home_team_trend[2]
        df.at[index, 'Home xGF% Trend'] = home_team_trend[3]
        df.at[index, 'Home SCF% Trend'] = home_team_trend[4]
        df.at[index, 'Home SH% Trend'] = home_team_trend[5]
        df.at[index, 'Home SV% Trend'] = home_team_trend[6]
        df.at[index, 'Home PDO Trend'] = home_team_trend[7]
        df.at[index, 'Home PPG Trend'] = home_team_trend[8]
        
        df.at[index, 'Away CF% Trend'] = away_team_trend[0]
        df.at[index, 'Away SF% Trend'] = away_team_trend[1]
        df.at[index, 'Away GF% Trend'] = away_team_trend[2]
        df.at[index, 'Away xGF% Trend'] = away_team_trend[3]
        df.at[index, 'Away SCF% Trend'] = away_team_trend[4]
        df.at[index, 'Away SH% Trend'] = away_team_trend[5]
        df.at[index, 'Away SV% Trend'] = away_team_trend[6]
        df.at[index, 'Away PDO Trend'] = away_team_trend[7]
        df.at[index, 'Away PPG Trend'] = away_team_trend[8]
        
    trend_columns = ['Home CF% Trend', 'Home SF% Trend', 'Home GF% Trend', 'Home xGF% Trend', 
                    'Home SCF% Trend', 'Home SH% Trend','Home SV% Trend', 'Home PDO Trend', 'Home PPG Trend',
                    'Away CF% Trend', 'Away SF% Trend', 'Away GF% Trend', "Away xGF% Trend", 'Away SCF% Trend', 'Away SH% Trend',
                    'Away SV% Trend', "Away PDO Trend", 'Away PPG Trend','Result' ]
    trend_df = df[trend_columns].copy()
    trend_df = trend_df[160:]

    trend_diff_df = pd.DataFrame({
        'Result': trend_df['Result'],
        'CF% Trend Difference': trend_df['Home CF% Trend'] - trend_df['Away CF% Trend'],
        'SF% Trend Difference': trend_df['Home SF% Trend'] - trend_df['Away SF% Trend'],
        'GF% Trend Difference': trend_df['Home GF% Trend'] - trend_df['Away GF% Trend'],
        'xGF% Trend Difference': trend_df['Home xGF% Trend'] - trend_df['Away xGF% Trend'],
        'SCF% Trend Difference': trend_df['Home SCF% Trend'] - trend_df['Away SCF% Trend'],
        'SH% Trend Difference': trend_df['Home SH% Trend'] - trend_df['Away SH% Trend'],
        'SV% Trend Difference': trend_df['Home SV% Trend'] - trend_df['Away SV% Trend'],
        'PDO Trend Difference': trend_df['Home PDO Trend'] - trend_df['Away PDO Trend'],
        'PPG Trend Difference': trend_df['Home PPG Trend'] - trend_df['Away PPG Trend']
    })

    #trend_diff_df.to_excel('18-19 trend difference data.xlsx', index=False)

    
    
    
    
    




    






    