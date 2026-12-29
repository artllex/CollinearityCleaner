# Author: Arkadiusz Pajda <arkadiusz.pajda.97@onet.pl>
# License: BSD 3 clause

import numpy as np
import pandas as pd
from typing import Optional, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.base import BaseEstimator, TransformerMixin
from data_classes.imputer import Imputer
from sklearn.preprocessing import TargetEncoder
from data_classes.encoder_selector import EncoderSelector
from sklearn.compose import ColumnTransformer


class CollinearityCleaner(BaseEstimator, TransformerMixin):
    def __init__(self, 
                 method: str = 'pearson', 
                 sort_by: str = 'gini',
                 heatmap_threshold: float = 0.9,
                 display_heatmap: bool = False,
                 compute_entropy: bool = False,
                 compute_gini: bool = True,
                 vif_threshold: float = 10000,
                 measure: str = 'gini',
                 hidden_cols: Optional[list] = None, 
                 cardinality_threshold: int = 5,
                 verbose: bool = True, 
                 remove_columns: bool = True, 
                 list_num_features: Optional[list] = None, 
                 list_cat_features: Optional[list] = None, 
                 seed: Optional[int] = None,
                 imp_custom_mapping: Optional[list] = None
                 ):
        """
        Inicjalizuje transformer do usuwania kolumn 
        z wysoką kolinearnością.

        Parametry:
        - method: Metoda obliczania korelacji (domyślnie 'pearson').
        - sort_by: Kryterium sortowania wyników miar impurity 
        ('gini' lub 'entropy').
        - heatmap_threshold: Próg korelacji do wyświetlania 
        mapy cieplnej.
        - display_heatmap: Czy wyświetlać mapę korelacji.
        - compute_entropy: Czy obliczać entropię jako miarę impurity.
        - compute_gini: Czy obliczać impurity Gini.
        - vif_threshold: Próg VIF, powyżej którego kolumna 
        zostanie rozważona do usunięcia.
        - measure: Miara impurity wykorzystywana przy porównywaniu 
        kolumn ('gini' lub 'entropy').
        - hidden_cols: Lista kolumn, które mają być zachowane.
        - cardinality_threshold: Próg liczby unikalnych wartości 
        do wyboru metod enkodowania.
        - verbose: Flaga sterująca wyświetlaniem komunikatów 
        diagnostycznych.
        - remove_columns: Czy faktycznie usuwać kolumny 
        podczas transformacji.
        - list_num_features: Lista kolumn numerycznych, 
        jeżeli jest już znana.
        - list_cat_features: Lista kolumn kategorycznych, 
        jeżeli jest już znana.
        - seed: Ziarno generatora losowego.
        - imp_custom_mapping: Konfiguracja z mapą imputacji.
        """
        self.method = method
        self.sort_by = sort_by
        self.heatmap_threshold = heatmap_threshold
        self.display_heatmap = display_heatmap
        self.compute_entropy = compute_entropy
        self.compute_gini = compute_gini
        self.vif_threshold = vif_threshold
        self.measure = measure
        self.hidden_cols = hidden_cols
        self.cardinality_threshold = cardinality_threshold
        self.verbose = verbose
        self.remove_columns = remove_columns
        self.list_num_features = list_num_features
        self.list_cat_features = list_cat_features
        self.seed = seed
        self.imp_custom_mapping = imp_custom_mapping

        self._printed_vif = False
        self._printed_cleaning = False

        self.X = None
        self.Y = None
        self.impurity_df = None
        self.corr_df = None
        self.corr_filtered = None
        self.heatmap_ax = None
        self.vif_df = None
        self.stats_df = None
        self.colinearity_df = None
        self.removed_columns_ = None
        self.X_removed_cols = None
        self._original_target_encoded_data_ = None
        self._target_encoded_columns = []

    def impurity(self, 
                 sort_by: Optional[str] = None,
                 compute_entropy: bool = False,
                 compute_gini: bool = True
                 ) -> pd.DataFrame:
        """
        Oblicza miary impurity (entropia oraz/lub impurity Gini) 
        dla każdej cechy.

        Dla każdej kolumny:
          - Iteruje po unikalnych wartościach,
          - Oblicza wagowaną wartość entropii i/lub impurity Gini 
          na podstawie rozkładu etykiet w y,
          - Dodaje wyniki do DataFrame.

        Parametry:
        - sort_by: Opcjonalne kryterium sortowania wyników 
        ('entropy' lub 'gini').
        - compute_entropy: Czy obliczać miarę entropii.
        - compute_gini: Czy obliczać impurity Gini.

        Zwraca:
        - DataFrame z kolumnami: Feature, Type, Entropy 
        oraz Gini Impurity (jeśli wyliczane).
        """
        def entropy(labels) -> float:
            values, counts = np.unique(labels, return_counts=True)
            probs = counts / counts.sum()
            return -np.sum([p * np.log2(p) for p in probs if p > 0])
        
        def gini(labels) -> float:
            values, counts = np.unique(labels, return_counts=True)
            probs = counts / counts.sum()
            return 1 - np.sum(probs**2)
        
        results = []
        total_count = len(self.X)
        n_features = len(self.X.columns)

        if self.verbose:
            print("Rozpoczęcie analizy miar impurity.")
        for idx, col in enumerate(self.X.columns):
            if self.verbose:
                print("Ocena impurity dla kolumny" 
                      f" {idx+1}/{n_features}: {col}")
            weighted_entropy = 0
            weighted_gini = 0
            
            for val in self.X[col].unique():
                mask = self.X[col] == val
                weight = mask.sum() / total_count
                if compute_entropy:
                    weighted_entropy += weight * entropy(self.Y[mask])
                if compute_gini:
                    weighted_gini += weight * gini(self.Y[mask])
            
            results.append({
                'Feature': col,
                'Type': self.X[col].dtype,
                'Entropy': weighted_entropy if compute_entropy else None,
                'Gini Impurity': weighted_gini if compute_gini else None
            })
        if self.verbose:
            print("")
        
        result_df = pd.DataFrame(results)
        
        if sort_by is not None:
            sort_by_lower = sort_by.lower()
            if sort_by_lower == 'entropy':
                result_df = result_df.sort_values(by='Entropy', ascending=True)
            elif sort_by_lower == 'gini':
                result_df = result_df.sort_values(by='Gini Impurity', 
                                                  ascending=True)
        
        self.impurity_df = result_df.copy()
        return result_df

    def correlation(self, threshold: float = 0.85, 
                    method: str = 'pearson', 
                    numeric_only: bool = True, 
                    display_heatmap: bool = True
                    ) -> Tuple[pd.DataFrame, pd.DataFrame, plt.Axes]:
        """
        Oblicza macierz korelacji między cechami i filtruje 
        te kolumny, które wykazują silną korelację.

        Działanie:
          - Oblicza pełną macierz korelacji dla X.
          - Filtruje kolumny, gdzie maksymalna wartość korelacji 
          (poza przekątną) przekracza zadany próg.
          - Generuje maskę i wyświetla heatmapę za pomocą biblioteki 
          seaborn, jeśli display_heatmap jest True.

        Parametry:
        - threshold: Próg, powyżej którego kolumna jest uznawana 
        za silnie skorelowaną.
        - method: Metoda obliczania korelacji 
        ('pearson', 'spearman', itp.).
        - numeric_only: Czy uwzględniać tylko kolumny numeryczne.
        - display_heatmap: Czy wyświetlić wygenerowaną heatmapę.

        Zwraca:
        - Pełną macierz korelacji, przefiltrowaną macierz korelacji 
        oraz obiekt osi (ax) z heatmapą.
        """
        if self.verbose:
            print("Analiza korelacji między cechami.")
        corr = self.X.corr(method=method, numeric_only=numeric_only)
        
        columns_to_keep = [col for col in corr.columns if corr[col]
                           .drop(index=col).abs().max() > threshold]
        corr_filtered = corr.loc[columns_to_keep, columns_to_keep].copy()
        np.fill_diagonal(corr_filtered.values, np.nan)

        if corr_filtered.empty:
            if self.verbose:
                print("Brak kolumn spełniających warunek" 
                      " korelacji > threshold.")
            return corr, corr_filtered, None
        
        mask = np.zeros_like(corr_filtered, dtype=bool)
        mask[np.triu_indices_from(mask)] = True
        np.fill_diagonal(mask, False)
        
        fig, ax = plt.subplots(figsize=(10, 5))
        plt.title("Mapa korelacji dla kolumn z wysoką korelacją", fontsize=14)
        heatmap = sns.heatmap(corr_filtered,
                              annot=True,
                              annot_kws={"fontsize": 10},
                              fmt='.2f',
                              linewidths=0.5,
                              cmap='RdBu',
                              mask=mask,
                              ax=ax)
        if display_heatmap:
            plt.show()
        else:
            plt.close(fig)
        
        self.corr_df = corr.copy()
        self.corr_filtered = corr_filtered.copy()
        self.heatmap_ax = heatmap
        if self.verbose:
            print("")
        return corr, corr_filtered, heatmap

    def vif(self, features: Optional[list] = None) -> pd.DataFrame:
        """
        Oblicza współczynnik VIF (Variance Inflation Factor) 
        dla kolumn numerycznych.

        Działanie:
          - Selekcjonuje kolumny numeryczne z X.
          - Dla każdej kolumny oblicza VIF i tworzy DataFrame 
          z wynikami.
          - Jeżeli przekazane są konkretne kolumny (features), 
          aktualizuje wartość VIF dla tych kolumn.

        Parametry:
        - features: Lista kolumn, dla których ma zostać 
        zaktualizowany VIF.

        Zwraca:
        - DataFrame z kolumnami: Feature i VIF, posortowany 
        malejąco według VIF.
        """
        X_numeric = self.X.select_dtypes(include=[np.number])
        if self.verbose and not self._printed_vif:
            print("Rozpoczęcie analizy VIF (Variance Inflation Factor).\n")
            self._printed_vif = True
        if self.vif_df is None or features is None:
            full_vif = []
            n_cols = X_numeric.shape[1]
            for i in range(X_numeric.shape[1]):
                if self.verbose: 
                    print("Ocena VIF dla kolumny" 
                          f" {i+1}/{n_cols}: {X_numeric.columns[i]}")
                vif_value = variance_inflation_factor(X_numeric.values, i)
                full_vif.append(vif_value)
            full_vif_df = pd.DataFrame({
                'Feature': X_numeric.columns,
                'VIF': full_vif
            })
            full_vif_df = (full_vif_df.sort_values(by='VIF', ascending=False)
                           .reset_index(drop=True))
            self.vif_df = full_vif_df.copy()
            if features is not None:
                return self.vif_df[self.vif_df['Feature'].isin(features)]
            else:
                return self.vif_df
        else:
            for feature in features:
                if feature in X_numeric.columns:
                    idx = X_numeric.columns.get_loc(feature)
                    new_vif = variance_inflation_factor(X_numeric.values, idx)
                    self.vif_df.loc[self.vif_df['Feature'] == feature
                                    , 'VIF'] = new_vif
            return self.vif_df[self.vif_df['Feature'].isin(features)]
        
    def refresh_stats_for_feature(self, feature: str) -> dict:
        """
        Aktualizuje statystyki dla pojedynczej cechy na podstawie 
        bieżących macierzy korelacji, impurity i VIF.

        Dla zadanej cechy:
          - Znajduje maksymalną korelację oraz odpowiadającą 
          jej cechę (MCF).
          - Aktualizuje w tabeli stats_df: wartość maksymalnej 
          korelacji, MCF, miary impurity MCF (entropia, Gini) 
          oraz VIF MCF.

        Parametry:
        - feature: Nazwa cechy, której statystyki 
        mają być odświeżone.

        Zwraca:
        - Słownik zawierający zaktualizowane statystyki 
        dla danej cechy.
        """
        if (self.stats_df is None or 
            feature not in self.stats_df["Feature"].values):
            if self.verbose:
                print(f"Cecha {feature} nie istnieje w self.stats_df")
            return {}
        
        if feature in self.corr_df.index:
            corr_series = self.corr_df.loc[feature].drop(labels=feature)
            if not corr_series.empty:
                max_corr_val = corr_series.abs().max()
                mcf = corr_series.abs().idxmax()
            else:
                max_corr_val = np.nan
                mcf = None
        else:
            max_corr_val = np.nan
            mcf = None

        if (mcf is not None and 
            self.impurity_df is not None and 
            mcf in self.impurity_df["Feature"].values):
            imp_row = self.impurity_df[self
                                       .impurity_df["Feature"] == mcf].iloc[0]
            mcf_entropy = imp_row["Entropy"]
            mcf_gini = imp_row.get("Gini Impurity", np.nan)
        else:
            mcf_entropy = np.nan
            mcf_gini = np.nan

        if (mcf is not None and 
            self.vif_df is not None and 
            mcf in self.vif_df["Feature"].values):
            mcf_vif = self.vif_df[self.vif_df["Feature"] == mcf].iloc[0]["VIF"]
        else:
            mcf_vif = np.nan

        self.stats_df.loc[self.stats_df["Feature"] == feature
                          , "Max Correlation"] = max_corr_val
        self.stats_df.loc[self.stats_df["Feature"] == feature
                          , "Max Correlated Feature (MCF)"] = mcf
        self.stats_df.loc[self.stats_df["Feature"] == feature
                          , "MCF Entropy"] = mcf_entropy
        self.stats_df.loc[self.stats_df["Feature"] == feature
                          , "MCF Gini"] = mcf_gini
        self.stats_df.loc[self.stats_df["Feature"] == feature
                          , "MCF VIF"] = mcf_vif

        updated_row = (self.stats_df[self.stats_df["Feature"] == feature]
                       .iloc[0].to_dict())
        return updated_row

    def colinearity_stats(
            self,
            impurity_df: Optional[pd.DataFrame] = None,
            corr_df: Optional[pd.DataFrame] = None,
            vif_df: Optional[pd.DataFrame] = None,
            method: str = 'pearson',
            sort_by: Optional[str] = None,
            heatmap_threshold: float = 0.85,
            display_heatmap: bool = True,
            compute_entropy: bool = False,
            compute_gini: bool = True
            ) -> pd.DataFrame:
        """
        Łączy wyniki obliczeń miar impurity, korelacji oraz VIF 
        dla każdej cechy.

        Działanie:
          - Jeśli nie przekazano DataFrame z wynikami impurity, 
          korelacji lub VIF, są one obliczane.
          - Dla każdej cechy wyznaczana jest maksymalna korelacja 
          i odpowiadająca jej cecha (MCF) wraz z miarami 
          (impurity, VIF).

        Parametry:
        - impurity_df: Opcjonalnie, DataFrame z wynikami impurity.
        - corr_df: Opcjonalnie, macierz korelacji.
        - vif_df: Opcjonalnie, DataFrame z wynikami VIF.
        - method: Metoda obliczania korelacji.
        - sort_by: Kryterium sortowania wyników impurity.
        - heatmap_threshold: Próg filtrowania korelacji.
        - display_heatmap: Czy wyświetlić heatmapę.
        - compute_entropy: Czy obliczać entropię.
        - compute_gini: Czy obliczać impurity Gini.

        Zwraca:
        - DataFrame zawierający statystyki kolinearności 
        dla każdej cechy.
        """
        if impurity_df is None:
            impurity_df = self.impurity(
                sort_by=sort_by, 
                compute_entropy=compute_entropy, 
                compute_gini=compute_gini
                )
        else:
            self.impurity_df = impurity_df.copy()
            
        if corr_df is None:
            corr_all, corr_filtered, _ = self.correlation(
                threshold=heatmap_threshold, 
                method=method, 
                display_heatmap=display_heatmap
                )
            corr_df = corr_all
        self.corr_df = corr_df.copy()
            
        if vif_df is None:
            vif_df = self.vif()
        self.vif_df = vif_df.copy()
        
        result_rows = []
        
        for idx, imp_row in impurity_df.iterrows():
            feature = imp_row['Feature']
            feature_type = imp_row['Type']
            entropy_val = imp_row['Entropy']
            gini_val = imp_row.get('Gini Impurity', 
                                   imp_row.get('Gini', np.nan))
            
            max_corr = np.nan
            max_corr_feature = None
            if feature in corr_df.index:
                corr_series = corr_df.loc[feature].drop(labels=feature)
                if not corr_series.empty:
                    abs_corr_series = corr_series.abs()
                    max_corr = abs_corr_series.max()
                    max_corr_feature = abs_corr_series.idxmax()
            
            if feature in vif_df['Feature'].values:
                vif_value = vif_df.loc[vif_df['Feature'] == feature
                                       , 'VIF'].values[0]
            else:
                vif_value = np.nan
            
            if max_corr_feature is not None:
                imp_row_corr = (
                    impurity_df[impurity_df['Feature'] == max_corr_feature]
                    )
                if not imp_row_corr.empty:
                    max_corr_entropy = imp_row_corr.iloc[0]['Entropy']
                    if 'Gini Impurity' in imp_row_corr.columns:
                        max_corr_gini = imp_row_corr.iloc[0]['Gini Impurity']
                    elif 'Gini' in imp_row_corr.columns:
                        max_corr_gini = imp_row_corr.iloc[0]['Gini']
                    else:
                        max_corr_gini = np.nan
                else:
                    max_corr_entropy = np.nan
                    max_corr_gini = np.nan
                
                vif_row_corr = vif_df[vif_df['Feature'] == max_corr_feature]
                if not vif_row_corr.empty:
                    max_corr_vif = vif_row_corr.iloc[0]['VIF']
                else:
                    max_corr_vif = np.nan
            else:
                max_corr_entropy = np.nan
                max_corr_gini = np.nan
                max_corr_vif = np.nan
            
            result_rows.append({
                'Feature': feature,
                'Type': feature_type,
                'Entropy': entropy_val,
                'Gini': gini_val,
                'VIF': vif_value,
                'Max Correlation': max_corr,
                'Max Correlated Feature (MCF)': max_corr_feature,
                'MCF Entropy': max_corr_entropy,
                'MCF Gini': max_corr_gini,
                'MCF VIF': max_corr_vif
            })
        
        self.stats_df = pd.DataFrame(result_rows)
        return self.stats_df
    
    def clean_high_vif_column(
            self, 
            vif_threshold: float = 10000, 
            measure: str = 'gini'
            ) -> dict:
        """
        Spośród kolumn o wysokim współczynniku VIF, wybiera jedną 
        do usunięcia na podstawie porównania miar impurity.

        Działanie:
          - Sprawdza, czy w tabeli statystyk (stats_df) istnieją 
          kolumny z VIF powyżej zadanego progu.
          - Wybiera kolumnę z najwyższym VIF oraz jej najbardziej 
          skorelowaną cechę (MCF).
          - Porównuje miarę impurity (entropy lub gini) obu kolumn 
          i decyduje, którą usunąć.
          - Usuwa wybraną kolumnę, zapisuje jej kopię i aktualizuje 
          macierze korelacji, VIF oraz statystyki.
        
        Parametry:
        - vif_threshold: Próg VIF powyżej którego kolumna 
        jest kandydatem do usunięcia.
        - measure: Miara impurity ('entropy' lub 'gini') 
        wykorzystywana do porównania.

        Zwraca:
        - Słownik z informacjami o usuniętej kolumnie, 
        porównaniu miar, kolumnie zachowanej oraz wartościach VIF.
        """
        if self.stats_df is None:
            if self.verbose:
                print("self.stats_df nie jest obliczone." 
                      " Najpierw wywołaj colinearity_stats().")
            return {"Removed Column": None}
        
        stats_df = self.stats_df.copy()
        filtered = stats_df[stats_df["VIF"] > vif_threshold]
        if filtered.empty:
            if self.verbose:
                print("Brak kolumn z VIF > vif_threshold. Nic nie usunięto.")
            return {"Removed Column": None}
        
        row = filtered.loc[filtered["VIF"].idxmax()]
        feature = row["Feature"]
        mcf = row["Max Correlated Feature (MCF)"]
        
        measure = measure.lower()
        if measure == 'entropy':
            feature_measure = row["Entropy"]
            mcf_measure = row["MCF Entropy"]
        elif measure == 'gini':
            feature_measure = row.get("Gini Impurity", row.get("Gini", np.nan))
            mcf_measure = row.get("MCF Gini", np.nan)
        else:
            raise ValueError(
                "Nieprawidłowa miara. Wybierz 'entropy' lub 'gini'."
                )
        
        # Wyświetlenie porównania kolumn
        if self.verbose and mcf is not None and not pd.isna(mcf_measure):
            print(
                f"Porównanie: {feature} (VIF: {row['VIF']:.3f}" 
                f", miara: {feature_measure:.3f}) vs "
                f"{mcf} (miara: {mcf_measure:.3f})."
                )
        
        if pd.isna(mcf_measure):
            col_to_remove = feature
            col_to_keep = None
        else:
            if feature_measure > mcf_measure:
                col_to_remove = feature
                col_to_keep = mcf
            else:
                col_to_remove = mcf
                col_to_keep = feature
        
        if col_to_remove not in self.X.columns:
            if self.verbose:
                print(f"Kolumna {col_to_remove}" 
                      " już nie występuje w self.X. Proces przerywany.")
            return {"Removed Column": None}
        
        # Zapis kopii usuniętej kolumny i aktualizacja X
        if not hasattr(self, "X_removed_cols") or self.X_removed_cols is None:
            self.X_removed_cols = pd.DataFrame()
        self.X_removed_cols[col_to_remove] = self.X[col_to_remove]
        self.X = self.X.drop(columns=[col_to_remove])
        
        # Aktualizacja macierzy korelacji po usunięciu kolumny
        if self.verbose:
            print("Aktualizacja macierzy korelacji po usunięciu kolumny.")
        self.corr_df = self.X.corr(method=self.method, numeric_only=True)
        columns_to_keep_corr = (
            [col for col in self.corr_df.columns 
             if self.corr_df[col].drop(index=col).abs().max() 
             > self.heatmap_threshold]
             )
        self.corr_filtered = (
            self.corr_df.loc[columns_to_keep_corr, columns_to_keep_corr].copy()
            )
        np.fill_diagonal(self.corr_filtered.values, np.nan)
        
        # Aktualizacja tabel statystyk
        stats_df = (stats_df[stats_df["Feature"] != col_to_remove]
                    .reset_index(drop=True))
        self.stats_df = stats_df.copy()
        if self.vif_df is not None:
            self.vif_df = (self.vif_df[self.vif_df["Feature"] != col_to_remove]
                           .reset_index(drop=True))
        if self.impurity_df is not None:
            self.impurity_df = (
                self.impurity_df[self.impurity_df["Feature"] != col_to_remove]
                .reset_index(drop=True)
                )
        
        # Przeliczenie VIF dla kolumn przekraczających próg
        if self.verbose:
            print("Przeliczanie VIF dla kolumn o VIF > threshold" 
                  " po usunięciu kolumny.")
        filtered_features = (
            self.stats_df[self.stats_df["VIF"] > vif_threshold]["Feature"]
            .tolist()
            )
        X_numeric = self.X.select_dtypes(include=[np.number])
        new_vif_dict = {}
        for col in filtered_features:
            if col in X_numeric.columns:
                idx = X_numeric.columns.get_loc(col)
                new_vif_value = variance_inflation_factor(X_numeric.values, 
                                                          idx)
                new_vif_dict[col] = new_vif_value
                if self.verbose:
                    print("Przeliczono VIF dla kolumny" 
                          f" {col}: {new_vif_value:.3f}")
        
        # Aktualizacja stats_df dla kolumn, z VIF > threshold
        for col, new_vif_value in new_vif_dict.items():
            if col in self.stats_df["Feature"].values:
                self.stats_df.loc[self.stats_df["Feature"] == col
                                  , "VIF"] = new_vif_value
        # Aktualizacja tabeli vif_df
        if self.vif_df is not None:
            for col, new_vif_value in new_vif_dict.items():
                if col in self.vif_df["Feature"].values:
                    self.vif_df.loc[self.vif_df["Feature"] == col
                                    , "VIF"] = new_vif_value
            self.vif_df = (
                self.vif_df[self.vif_df["Feature"]
                            .isin(self.stats_df["Feature"])]
                            .reset_index(drop=True)
                            )
        
        # Aktualizacja finalnej tabeli statystyk
        if self.verbose:
            print("Aktualizacja finalnej tabeli statystyk.")
        updated_stats = self.stats_df.copy()
        
        for idx, row in updated_stats.iterrows():
            feature = row['Feature']
            if feature in self.vif_df['Feature'].values:
                new_vif = self.vif_df.loc[self.vif_df['Feature'] == feature
                                          , 'VIF'].values[0]
                updated_stats.loc[idx, 'VIF'] = new_vif
            
            max_corr = np.nan
            max_corr_feature = None
            if feature in self.corr_df.index:
                corr_series = self.corr_df.loc[feature].drop(labels=feature)
                if not corr_series.empty:
                    abs_corr_series = corr_series.abs()
                    max_corr = abs_corr_series.max()
                    max_corr_feature = abs_corr_series.idxmax()
            updated_stats.loc[idx, 'Max Correlation'] = max_corr
            (updated_stats
             .loc[idx, 'Max Correlated Feature (MCF)']) = max_corr_feature
            
            if (pd.notna(max_corr_feature)
                and (self.impurity_df is not None)
                and (max_corr_feature in self.impurity_df['Feature'].values)):
                mcf_row = (self.impurity_df[self.impurity_df['Feature'] 
                                            == max_corr_feature].iloc[0])
                updated_stats.loc[idx, 'MCF Entropy'] = mcf_row['Entropy']
                if 'Gini Impurity' in mcf_row:
                    (updated_stats
                     .loc[idx, 'MCF Gini']) = mcf_row['Gini Impurity']
                elif 'Gini' in mcf_row:
                    updated_stats.loc[idx, 'MCF Gini'] = mcf_row['Gini']
                else:
                    updated_stats.loc[idx, 'MCF Gini'] = np.nan
            else:
                updated_stats.loc[idx, 'MCF Entropy'] = np.nan
                updated_stats.loc[idx, 'MCF Gini'] = np.nan
        
        self.stats_df = updated_stats
        
        result = {
            "Removed Column": col_to_remove,
            "Removed Details": { measure.capitalize(): feature_measure },
            "Kept Column": col_to_keep,
            "Old VIF": row["VIF"]
        }
        
        if (col_to_keep is not None and 
            col_to_keep in self.stats_df["Feature"].values):
            kept_row = (
                self.stats_df[self.stats_df["Feature"] == col_to_keep].iloc[0]
                )
            if measure == 'entropy':
                kept_measure = kept_row["Entropy"]
            elif measure == 'gini':
                kept_measure = kept_row.get("Gini", np.nan)
            result["Kept Details"] = { measure.capitalize(): kept_measure }
            new_vif_for_kept = kept_row["VIF"]
            result["New VIF"] = new_vif_for_kept
            if self.verbose:
                print(f"Nowa wartość VIF dla kolumny" 
                      f" {col_to_keep}: {new_vif_for_kept:.3f}.")
        else:
            result["Kept Details"] = { measure.capitalize(): np.nan }
            result["New VIF"] = None
        
        return result

    def recursive_clean_high_vif(
            self, 
            vif_threshold: float = 10000, 
            measure: str = 'gini'
            ) -> pd.DataFrame:
        """
        Rekurencyjnie usuwa kolumny o wysokim współczynniku VIF.

        Działanie:
          - W pętli wywołuje metodę clean_high_vif_column,
          - Usuwa kolumny aż do momentu, gdy żadna kolumna 
          nie przekroczy zadeklarowanego progu VIF.
        
        Parametry:
        - vif_threshold: Próg VIF do usuwania kolumn.
        - measure: Miara impurity ('entropy' lub 'gini') 
        wykorzystywana przy porównaniu.

        Zwraca:
        - DataFrame podsumowujący wszystkie operacje 
        usuwania kolumn.
        """
        results = []
        while True:
            result = self.clean_high_vif_column(
                vif_threshold=vif_threshold, measure=measure
                )
            if result.get("Removed Column") is None:
                break
            results.append(result)
        return pd.DataFrame(results)
    
    def restore_columns(self, columns: list) -> None:
        """
        Przywraca kolumny, które zostały wcześniej usunięte.

        Działanie:
          - Dla każdej kolumny z listy 'columns' sprawdza, 
          czy znajduje się ona w zapisie usuniętych kolumn 
          (X_removed_cols),
          - Jeśli tak, przywraca kolumnę do zbioru danych X 
          oraz usuwa ją z zapisu X_removed_cols.

        Parametry:
        - columns: Lista nazw kolumn do przywrócenia.
        """
        if not hasattr(self, "X_removed_cols") or self.X_removed_cols.empty:
            if self.verbose:
                print("Brak kolumn do przywrócenia" 
                      " (self.X_removed_cols jest pusty).")
            return
        
        for col in columns:
            if col in self.X_removed_cols.columns:
                self.X[col] = self.X_removed_cols[col]
                self.X_removed_cols.drop(columns=[col], inplace=True)
                if self.verbose:
                    print(f"Przywrócono kolumnę: {col}")
            else:
                if self.verbose:
                    print(f"Kolumna {col} nie znajduje" 
                          " się w self.X_removed_cols.")
    
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series
    ) -> "CollinearityCleaner":
        """
        Dopasowuje transformer do danych X i etykiet y.

        Działanie:
          - Przeprowadza preprocessing danych 
          (imputacja, target encoding, usuwanie kolumn ukrytych),
          - Oblicza statystyki kolinearności 
          (impurity, korelacje, VIF),
          - Rekurencyjnie usuwa kolumny o wysokim współczynniku VIF.
        
        Parametry:
        - X: DataFrame z danymi wejściowymi.
        - y: Series z etykietami docelowymi.

        Zwraca:
        - Odwołanie do obiektu transformer (self).
        """
        if self.verbose:
            print("Dopasowanie transformera CollinearityCleaner.")
                
        X = self.preprocess_pipeline(
            X, y, 
            cardinality_threshold=self.cardinality_threshold, 
            seed=self.seed
            )
        
        # Przechowywanie danych kolumn ukrytych
        if self.hidden_cols:
            if (hasattr(self, 'preproc_hidden_columns_') and 
                self.preproc_hidden_columns_ is not None):
                self.hidden_columns_data_ = self.preproc_hidden_columns_
            else:
                available_hidden = [col for col in self.hidden_cols 
                                    if col in X.columns]
                self.hidden_columns_data_ = X[available_hidden].copy()
            X_clean = X.copy()
        else:
            X_clean = X.copy()
        
        self.X = X_clean
        self.Y = y

        self.colinearity_stats(
            method=self.method, 
            sort_by=self.sort_by, 
            heatmap_threshold=self.heatmap_threshold, 
            display_heatmap=self.display_heatmap, 
            compute_entropy=self.compute_entropy, 
            compute_gini=self.compute_gini
        )
        self.colinearity_df = self.recursive_clean_high_vif(
            vif_threshold=self.vif_threshold, measure=self.measure
        )
        if self.colinearity_df.empty:
            self.removed_columns_ = []
        else:
            self.removed_columns_ = (self.colinearity_df["Removed Column"]
                                     .dropna().tolist())
            if self.verbose:
                print(f"Kolumny odrzucone ({len(self.removed_columns_)}):"
                      , self.removed_columns_)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Przekształca nowe dane X usuwając kolumny wykryte 
        podczas fit().

        Działanie:
          - Usuwa z X kolumny, które zostały oznaczone 
          do usunięcia (z wyjątkiem kolumn ukrytych),
          - Przywraca kolumny ukryte, jeżeli wcześniej 
          zostały zapisane.
          - (Opcjonalnie – fragment przywracający oryginalne 
          wartości po target encoding jest zakomentowany.)

        Parametry:
        - X: DataFrame z danymi do transformacji.

        Zwraca:
        - Przekształcony DataFrame.
        """
        if self.remove_columns:
            if self.removed_columns_ is None:
                raise ValueError(
                    "Transformer nie został dopasowany. " 
                    "Najpierw wywołaj metodę fit()."
                )
            # Usuwa kolumny, które nie należą do kolumn ukrytych
            cols_to_drop = [col for col in self.removed_columns_ 
                            if col not in self.hidden_cols]
            self.cleaned_X = X.drop(columns=cols_to_drop, errors='ignore')
        else:
            self.cleaned_X = X.copy(deep=False)

        if self.verbose:
            print("Przetworzony DataFrame zapisany został w self.cleaned_X.")
        
        # Przywraca kolumny ukryte, których nie ma w self.cleaned_X
        if (self.hidden_cols and 
            hasattr(self, 'hidden_columns_data_') and 
            self.hidden_columns_data_ is not None):
            for col in self.hidden_cols:
                if (col not in self.cleaned_X.columns and 
                     col in self.hidden_columns_data_.columns):
                    self.cleaned_X[col] = self.hidden_columns_data_[col]
            
        return self.cleaned_X

    def fit_transform(
        self,
        X: pd.DataFrame,
        y: pd.Series
    ) -> pd.DataFrame:
        """
        Łączy dopasowanie (fit) oraz transformację 
        (transform) danych.

        Parametry:
        - X: DataFrame z danymi wejściowymi.
        - y: Series z etykietami docelowymi.

        Zwraca:
        - Przekształcony DataFrame po wykonaniu fit() 
        oraz transform().
        """
        return self.fit(X, y).transform(X)
    
    def preprocess_pipeline(
            self, 
            X, 
            y, 
            cardinality_threshold=5, 
            seed=None
            ):
        """
        Przeprowadza preprocessing przed analizą kolinearności.

        Etapy:
          - Automatyczne wykrywanie kolumn kategorycznych 
          (jeśli nie podano ich ręcznie).
          - Wykorzystanie EncoderSelector do wyznaczenia 
          kolumn do enkodowania i ukrycia (hidden_cols).
          - Usunięcie kolumn ukrytych z danych (zachowanie kopii 
          do późniejszego przywracania).
          - Imputacja brakujących wartości przy użyciu klasy Imputer.
          - Target encoding dla kolumn kategorycznych przy użyciu 
          TargetEncoder oraz ColumnTransformer.

        Parametry:
        - X: DataFrame z danymi wejściowymi.
        - y: Series z etykietami docelowymi.
        - cardinality_threshold: Próg liczby 
        unikalnych wartości do wyboru metod enkodowania.
        - seed: Ziarno generatora losowego.
        - imp_custom_mapping: Konfiguracja z mapą imputacji.

        Zwraca:
        - Przetworzony DataFrame, gotowy do analizy kolinearności.
        """
        if self.list_num_features is None:
            self.list_num_features = (X.select_dtypes(['numeric'])
                                      .columns.tolist())
        
        if self.list_cat_features is None:
            self.list_cat_features = (X.select_dtypes(['object', 'category'])
                                      .columns.tolist())
            
        encoder_selector = EncoderSelector(
            cardinality_threshold=cardinality_threshold,
            list_cat_features=self.list_cat_features
        )
        hidden_cols = set(
            (self.hidden_cols or []) +
            (encoder_selector.fit(X).onehot_encoding_cols_ or [])
        )
        self.hidden_cols = list(hidden_cols)
        
        if self.hidden_cols:
            self.preproc_hidden_columns_ = X[self.hidden_cols].copy()
            X = X.drop(columns=self.hidden_cols)
        else:
            self.preproc_hidden_columns_ = None

        imputer = Imputer(
            list_num_cols=self.list_num_features,
            list_cat_cols=self.list_cat_features,
            imp_custom_mapping=self.imp_custom_mapping,
            n_iter=1,
            n_iter_pmm=1,
            seed=seed,
            verbose=False,
            save_plots=False
            )
        X_imputed = imputer.fit_transform(X, y)
        
        target_encoder = (
            TargetEncoder(
                target_type="continuous", smooth='auto', random_state=seed
                )
            )
        valid_cat_features = [col for col in self.list_cat_features 
                              if col in X_imputed.columns]
        col_transformer = ColumnTransformer(
            transformers=[
                ('target_encoder', target_encoder, valid_cat_features)
            ],
            remainder='passthrough'
        )
        X_transformed = (
            col_transformer.fit_transform(X_imputed, y.values.ravel())
            )
        X_cols = X_imputed.columns.tolist()
        
        colinearity_analysis_X = pd.DataFrame(
            X_transformed, columns=X_cols, index=X_imputed.index
            )
        return colinearity_analysis_X
    
    @staticmethod
    def rm_colinear_cols(
        ds, 
        config, 
        list_num_cols, 
        list_cat_cols, 
        execute=False
        ):
        """
        Wykrywa i usuwa kolumny współliniowe z danych.

        Parametry:
        - ds: obiekt danych zawierający ds.X, 
        ds.y oraz metodę add_to_other_cols()
        - config: obiekt konfiguracyjny zawierający:
            - f_selection: dict z parametrami CollinearityCleaner
            - verbose: bool
            - colin_hidd_cols: lista ukrytych kolumn
            - random_state: int
        - list_num_cols: lista kolumn numerycznych
        - list_cat_cols: lista kolumn kategorycznych
        - execute: aktywacja funkcji

        Zwraca:
        - cleaner.stats_df 
        (DataFrame ze statystykami współliniowości) lub None
        """
        if not execute:
            return None

        cleaner = CollinearityCleaner(
            vif_threshold=config.f_selection["vif_threshold"], 
            cardinality_threshold=config.f_selection["cardinality_threshold"],
            verbose=config.verbose,
            hidden_cols=config.colin_hidd_cols,
            list_num_features=list_num_cols,
            list_cat_features=list_cat_cols,
            seed=config.seed
        )
        _ = cleaner.fit_transform(ds.X, ds.y)
        ds.add_to_other_cols(cleaner.removed_columns_)
        stats_df = cleaner.stats_df
        del cleaner
        
        return stats_df


# Przykłady użycia:
if __name__ == "__main__":
    import numpy as np
    import pandas as pd
    from data_classes.colinearity import CollinearityCleaner

    np.random.seed(42)
    
    # Generowanie przykładowych danych:
    n_samples = 100
    feature1 = np.random.randn(n_samples)
    feature2 = feature1 * 0.99 + np.random.randn(n_samples) * 0.01
    df = pd.DataFrame({
        "feature1": feature1,
        "feature2": feature2,
        "feature3": np.random.randn(n_samples),
        "cat1": np.random.choice(["A", "B", "C"], size=n_samples),
        "target": np.random.choice([0, 1], size=n_samples)
    })
    
    # Przygotowanie obiektu podobnego do DataSet
    class DummyDS:
        pass
    
    ds = DummyDS()
    ds.X = df.drop(columns="target")
    ds.y = df["target"]
    
    # Automatyczne wykrycie kolumn kategorycznych
    list_cat_cols = (ds.X.select_dtypes(include=["object", "category"])
                     .columns.tolist())
    print("Lista kolumn kategorycznych:", list_cat_cols)
    
    # Inicjalizacja transformera CollinearityCleaner
    cleaner = (
        CollinearityCleaner(
            verbose=True,
            vif_threshold=5,
            hidden_cols=[],
            cardinality_threshold=5,
            list_cat_features=list_cat_cols,
            seed=42
            )
        )
    
    # Dopasowanie transformera i przekształcenie danych
    X_cleaned = cleaner.fit_transform(ds.X, ds.y)
    
    print("\nPrzekształcony DataFrame (pierwsze 5 wierszy):")
    print(X_cleaned.head())
    
    # Informacja o usuniętych kolumnach
    print("\nUsunięte kolumny:", cleaner.removed_columns_)