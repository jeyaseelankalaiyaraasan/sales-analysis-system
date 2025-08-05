import pandas as pd
import os
import matplotlib.pyplot as plt
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from tabulate import tabulate

from typing import List, Dict, Tuple, Optional

# Singleton pattern for database connection
class DatabaseConnection:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialize()
        return cls._instance

    def _initialize(self):
        self.sales_data = None
        self.purchase_data = None
        self.loaded_files = set()

    def load_data(self, sales_path: str, purchase_path: str):
        if sales_path not in self.loaded_files:
            self.sales_data = pd.read_csv(sales_path)
            # Convert date column to string for consistent filtering
            self.sales_data['Date'] = pd.to_datetime(self.sales_data['Date']).dt.strftime('%Y-%m-%d')
            self.loaded_files.add(sales_path)
        if purchase_path not in self.loaded_files:
            self.purchase_data = pd.read_csv(purchase_path)
            self.purchase_data['Date'] = pd.to_datetime(self.purchase_data['Date']).dt.strftime('%Y-%m-%d')
            self.loaded_files.add(purchase_path)

    def get_sales_data(self) -> pd.DataFrame:
        return self.sales_data

    def get_purchase_data(self) -> pd.DataFrame:
        return self.purchase_data

# Strategy pattern for analysis types
class AnalysisStrategy(ABC):
    @abstractmethod
    def analyze(self, data: pd.DataFrame, params: dict) -> Tuple[plt.Figure, pd.DataFrame]:
        pass

class MonthlyBranchSalesAnalysis(AnalysisStrategy):
    def analyze(self, data: pd.DataFrame, params: dict) -> Tuple[plt.Figure, pd.DataFrame]:
        month = params.get('month')
        year = params.get('year')
        branch = params.get('branch')

        if branch:
            # Case 2: Specific branch, show monthly trend
            filtered = data[
                (data['Branch_ID'] == branch) &
                (data['Date'].str.startswith(f"{year}"))
            ].copy()  # Create explicit copy to avoid SettingWithCopyWarning

            # Convert to datetime and extract month
            filtered['Date'] = pd.to_datetime(filtered['Date'])
            filtered['Month'] = filtered['Date'].dt.month

            monthly_sales = filtered.groupby('Month')['Total_Amount'].sum().reset_index()

            fig, ax = plt.subplots(figsize=(10, 6))
            ax.plot(monthly_sales['Month'], monthly_sales['Total_Amount'], marker='o')
            ax.set_title(f"Monthly Sales Trend for Branch {branch} - {year}")
            ax.set_xlabel("Month")
            ax.set_ylabel("Total Sales Amount")
            ax.set_xticks(range(1, 13))

            return fig, monthly_sales.rename(columns={'Month': 'Month (1-12)', 'Total_Amount': 'Total Sales'})
        else:
            # Case 1: All branches for specific month
            filtered = data[data['Date'].str.startswith(f"{year}-{month:02d}")]
            branch_sales = filtered.groupby('Branch_ID')['Total_Amount'].sum().reset_index()

            fig, ax = plt.subplots(figsize=(10, 6))
            ax.bar(branch_sales['Branch_ID'], branch_sales['Total_Amount'])
            ax.set_title(f"Branch Sales Comparison - {month}/{year}")
            ax.set_xlabel("Branch ID")
            ax.set_ylabel("Total Sales Amount")

            return fig, branch_sales.rename(columns={'Total_Amount': 'Total Sales'})

class PriceAnalysis(AnalysisStrategy):
    def analyze(self, data: pd.DataFrame, params: dict) -> Tuple[plt.Figure, pd.DataFrame]:
        product_id = params.get('product_id')
        start_date = params.get('start_date')
        end_date = params.get('end_date')

        # Get product name for title
        product_name = data[data['Product_ID'] == product_id]['Product_Name'].iloc[0]

        filtered = data[
            (data['Product_ID'] == product_id) &
            (data['Date'] >= start_date) &
            (data['Date'] <= end_date)
        ].copy()  # Create explicit copy to avoid SettingWithCopyWarning

        # Convert to datetime and extract month-year
        filtered['Date'] = pd.to_datetime(filtered['Date'])
        filtered['Month'] = filtered['Date'].dt.to_period('M')

        price_trend = filtered.groupby('Month')['Unit_Price'].mean().reset_index()
        price_trend['Month'] = price_trend['Month'].astype(str)

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(price_trend['Month'], price_trend['Unit_Price'], marker='o')
        ax.set_title(f"Price Trend for {product_name} ({product_id})")
        ax.set_xlabel("Month")
        ax.set_ylabel("Unit Price")
        plt.xticks(rotation=45)

        return fig, price_trend.rename(columns={'Unit_Price': 'Average Price'})

class WeeklySalesAnalysis(AnalysisStrategy):
    def analyze(self, data: pd.DataFrame, params: dict) -> Tuple[plt.Figure, pd.DataFrame]:
        month = params.get('month')
        year = params.get('year')

        # Filter data for the specific month and year
        filtered = data[data['Date'].str.startswith(f"{year}-{month:02d}")].copy()  # Already has .copy()

        # Convert to datetime
        filtered['Date'] = pd.to_datetime(filtered['Date'])

        # Assign week numbers (1 to 4/5 based on the month)
        filtered['Week'] = ((filtered['Date'].dt.day - 1) // 7 + 1).clip(upper=4)

        # Group by week and sum sales
        weekly_sales = filtered.groupby('Week')['Total_Amount'].sum().reset_index()
        weekly_sales['Week'] = weekly_sales['Week'].apply(lambda x: f"Week {x}")

        # Create the bar chart
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.bar(
            weekly_sales['Week'],
            weekly_sales['Total_Amount']
        )
        ax.set_title(f"Weekly Sales Analysis for {month}/{year}")
        ax.set_xlabel("Week")
        ax.set_ylabel("Total Sales Amount")
        plt.xticks(rotation=0)

        return fig, weekly_sales.rename(columns={'Total_Amount': 'Weekly Sales'})

class ProductPreferenceAnalysis(AnalysisStrategy):
    def analyze(self, data: pd.DataFrame, params: dict) -> Tuple[plt.Figure, pd.DataFrame]:
        month = params.get('month')
        year = params.get('year')
        branch = params.get('branch')

        filtered = data[
            (data['Date'].str.startswith(f"{year}-{month:02d}")) &
            (data['Branch_ID'] == branch if branch else True)
        ]

        # Group by product and sum quantities
        product_preference = filtered.groupby(['Product_ID', 'Product_Name'])['Sale_Quantity'].sum().reset_index()
        product_preference = product_preference.sort_values('Sale_Quantity', ascending=False)

        # Limit to top 15 products for better visualization
        top_products = product_preference.head(15)

        fig, ax = plt.subplots(figsize=(12, 8))
        if branch:
            ax.bar(
                top_products['Product_Name'],
                top_products['Sale_Quantity']
            )
            ax.set_title(f"Top Products by Sales Quantity - Branch {branch} ({month}/{year})")
        else:
            ax.bar(
                top_products['Product_Name'],
                top_products['Sale_Quantity']
            )
            ax.set_title(f"Top Products by Sales Quantity - All Branches ({month}/{year})")
        ax.set_xlabel("Product")
        ax.set_ylabel("Total Units Sold")
        plt.xticks(rotation=45)

        return fig, product_preference.rename(columns={'Sale_Quantity': 'Units Sold'})

class SalesDistributionAnalysis(AnalysisStrategy):
    def analyze(self, sales_data: pd.DataFrame, purchase_data: pd.DataFrame, params: dict) -> Tuple[plt.Figure, pd.DataFrame]:
        branch = params.get('branch')
        start_date = params.get('start_date')
        end_date = params.get('end_date')

        # Filter sales data
        sales_filtered = sales_data[
            (sales_data['Branch_ID'] == branch) &
            (sales_data['Date'] >= start_date) &
            (sales_data['Date'] <= end_date)
        ]

        # Filter purchase data
        purchase_filtered = purchase_data[
            (purchase_data['Branch_ID'] == branch) &
            (purchase_data['Date'] >= start_date) &
            (purchase_data['Date'] <= end_date)
        ]

        # Group sales by product
        sales_grouped = sales_filtered.groupby('Product_ID').agg({
            'Sale_Quantity': 'sum',
            'Total_Amount': 'sum'
        }).reset_index()

        # Group purchases by product
        purchase_grouped = purchase_filtered.groupby('Product_ID')['Purchase_Qty'].sum().reset_index()

        # Merge sales and purchase data
        merged = pd.merge(
            sales_grouped,
            purchase_grouped,
            on='Product_ID',
            how='left'
        ).fillna(0)

        # Calculate percentage
        merged['Percentage_Sold'] = (merged['Sale_Quantity'] / merged['Purchase_Qty'].replace(0, 1)) * 100

        # Get product names
        product_names = sales_filtered[['Product_ID', 'Product_Name']].drop_duplicates()
        merged = pd.merge(merged, product_names, on='Product_ID', how='left')

        # Sort by percentage and filter out products with no purchases
        merged = merged[merged['Purchase_Qty'] > 0].sort_values('Percentage_Sold', ascending=False)

        # Limit to top 15 products for better visualization
        top_products = merged.head(15)

        fig, ax = plt.subplots(figsize=(14, 8))
        ax.bar(
            top_products['Product_Name'],
            top_products['Percentage_Sold']
        )
        ax.set_title(f"Sales Distribution Analysis - Branch {branch}")
        ax.set_xlabel("Product")
        ax.set_ylabel("Percentage of Purchases Sold (%)")
        plt.xticks(rotation=45)

        return fig, merged[['Product_Name', 'Purchase_Qty', 'Sale_Quantity', 'Percentage_Sold']].rename(
            columns={
                'Purchase_Qty': 'Purchased Quantity',
                'Sale_Quantity': 'Sold Quantity',
                'Percentage_Sold': 'Sold (%)'
            })

# Context class to use strategies
class SalesAnalyzer:
    def __init__(self):
        self.strategy = None
        self.db = DatabaseConnection()

    def set_strategy(self, strategy: AnalysisStrategy):
        self.strategy = strategy

    def perform_analysis(self, params: dict) -> Tuple[plt.Figure, pd.DataFrame]:
        if not self.strategy:
            raise ValueError("Analysis strategy not set")

        sales_data = self.db.get_sales_data()
        purchase_data = self.db.get_purchase_data()

        if isinstance(self.strategy, SalesDistributionAnalysis):
            return self.strategy.analyze(sales_data, purchase_data, params)
        else:
            return self.strategy.analyze(sales_data, params)

# Factory pattern for analysis creation
class AnalysisFactory:
    @staticmethod
    def create_analysis(analysis_type: str) -> AnalysisStrategy:
        if analysis_type == "monthly_branch":
            return MonthlyBranchSalesAnalysis()
        elif analysis_type == "price":
            return PriceAnalysis()
        elif analysis_type == "weekly":
            return WeeklySalesAnalysis()
        elif analysis_type == "product_preference":
            return ProductPreferenceAnalysis()
        elif analysis_type == "sales_distribution":
            return SalesDistributionAnalysis()
        else:
            raise ValueError(f"Unknown analysis type: {analysis_type}")

# User Interface
class SalesAnalysisUI:
    def __init__(self):
        self.analyzer = SalesAnalyzer()
        self.db = DatabaseConnection()

    def load_data(self):
        sales_path = "Copy of food_city_sales_6months.csv"  # Default file names
        purchase_path = "Food_City_Product_Stock_Jan_to_June_2024.csv"

        # Allow user to override defaults
        custom = input("Use default files (y/n)? ").lower() != 'y'
        if custom:
            sales_path = input("Enter path to sales data CSV: ")
            purchase_path = input("Enter path to purchase data CSV: ")

        if not os.path.exists(sales_path) or not os.path.exists(purchase_path):
            print("Error: One or both files do not exist")
            return False

        self.db.load_data(sales_path, purchase_path)
        print("Data loaded successfully")
        return True

    def run(self):
        print("Supermarket Sales Analysis System")
        print("--------------------------------")

        if not self.load_data():
            return

        while True:
            print("\nMain Menu:")
            print("1. Monthly Sales Analysis by Branch")
            print("2. Product Price Analysis")
            print("3. Weekly Sales Analysis")
            print("4. Product Preference Analysis")
            print("5. Sales Distribution Analysis")
            print("6. Exit")

            choice = input("Enter your choice (1-6): ")

            try:
                if choice == "1":
                    self.monthly_branch_analysis()
                elif choice == "2":
                    self.price_analysis()
                elif choice == "3":
                    self.weekly_analysis()
                elif choice == "4":
                    self.product_preference_analysis()
                elif choice == "5":
                    self.sales_distribution_analysis()
                elif choice == "6":
                    print("Exiting system...")
                    break
                else:
                    print("Invalid choice. Please try again.")
            except Exception as e:
                print(f"An error occurred: {str(e)}")

    def monthly_branch_analysis(self):
        print("\nMonthly Branch Sales Analysis")
        print("----------------------------")
        print("Options:")
        print("1. Compare all branches for a specific month")
        print("2. Show monthly trend for a specific branch")

        option = input("Select option (1 or 2): ")

        if option == "1":
            year = int(input("Enter year (e.g., 2025): "))
            month = int(input("Enter month (1-12): "))
            branch = None
        elif option == "2":
            year = int(input("Enter year (e.g., 2025): "))
            month = None
            branch = input("Enter branch ID (e.g., B001): ")
        else:
            print("Invalid option")
            return

        params = {
            'year': year,
            'month': month,
            'branch': branch
        }

        self.analyzer.set_strategy(AnalysisFactory.create_analysis("monthly_branch"))
        fig, results = self.analyzer.perform_analysis(params)

        print("\nResults:")
        print(tabulate(results, headers='keys', tablefmt='psql', showindex=False))

        plt.tight_layout()
        plt.show()

    def price_analysis(self):
        print("\nProduct Price Analysis")
        print("---------------------")

        # Show available products
        sales_data = self.db.get_sales_data()
        unique_products = sales_data[['Product_ID', 'Product_Name']].drop_duplicates()
        print("\nAvailable Products:")
        print(tabulate(unique_products, headers='keys', tablefmt='psql', showindex=False))

        product_id = input("\nEnter product ID (e.g., P001): ")
        start_date = input("Enter start date (YYYY-MM-DD): ")
        end_date = input("Enter end date (YYYY-MM-DD): ")

        params = {
            'product_id': product_id,
            'start_date': start_date,
            'end_date': end_date
        }

        self.analyzer.set_strategy(AnalysisFactory.create_analysis("price"))
        fig, results = self.analyzer.perform_analysis(params)

        print("\nResults:")
        print(tabulate(results, headers='keys', tablefmt='psql', showindex=False))

        plt.tight_layout()
        plt.show()

    def weekly_analysis(self):
        print("\nWeekly Sales Analysis")
        print("---------------------")

        year = int(input("Enter year (e.g., 2025): "))
        month = int(input("Enter month (1-12): "))

        params = {
            'year': year,
            'month': month
        }

        self.analyzer.set_strategy(AnalysisFactory.create_analysis("weekly"))
        fig, results = self.analyzer.perform_analysis(params)

        print("\nResults:")
        print(tabulate(results, headers='keys', tablefmt='psql', showindex=False))

        plt.tight_layout()
        plt.show()

    def product_preference_analysis(self):
        print("\nProduct Preference Analysis")
        print("--------------------------")

        year = int(input("Enter year (e.g., 2025): "))
        month = int(input("Enter month (1-12): "))

        print("\nOptions:")
        print("1. For a specific branch")
        print("2. For all branches")
        option = input("Select option (1 or 2): ")

        if option == "1":
            branch = input("Enter branch ID (e.g., B001): ")
        else:
            branch = None

        params = {
            'year': year,
            'month': month,
            'branch': branch
        }

        self.analyzer.set_strategy(AnalysisFactory.create_analysis("product_preference"))
        fig, results = self.analyzer.perform_analysis(params)

        print("\nResults:")
        print(tabulate(results, headers='keys', tablefmt='psql', showindex=False))

        plt.tight_layout()
        plt.show()

    def sales_distribution_analysis(self):
        print("\nSales Distribution Analysis")
        print("--------------------------")

        branch = input("Enter branch ID (e.g., B001): ")
        start_date = input("Enter start date (YYYY-MM-DD): ")
        end_date = input("Enter end date (YYYY-MM-DD): ")

        params = {
            'branch': branch,
            'start_date': start_date,
            'end_date': end_date
        }

        self.analyzer.set_strategy(AnalysisFactory.create_analysis("sales_distribution"))
        fig, results = self.analyzer.perform_analysis(params)

        print("\nResults:")
        print(tabulate(results, headers='keys', tablefmt='psql', showindex=False))

        plt.tight_layout()
        plt.show()

# Main entry point
if __name__ == "__main__":
    ui = SalesAnalysisUI()
    ui.run()