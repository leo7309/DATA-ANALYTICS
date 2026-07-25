import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import numpy as np
import joblib
import os
import sys

class PricingEffectivenessGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Pricing Effectiveness Prediction")
        self.root.geometry("800x700")
        
        # Load model, encoder, and data
        try:
            print("Loading model...")
            self.model = joblib.load("decision_tree_model.pkl")
            print("Model loaded successfully")
            
            print("Loading encoder...")
            self.encoder = joblib.load("one_hot_encoder.pkl")
            print("Encoder loaded successfully")
            
            print("Loading test data...")
            self.test_data = pd.read_csv("X_test_with_target.csv")
            print(f"Test data loaded: {len(self.test_data)} rows")
            
            self.feature_columns = [col for col in self.test_data.columns if col != 'Pricing_Effectiveness']
            print(f"Feature columns: {len(self.feature_columns)}")
            
            # Define the original feature columns before encoding
            self.original_features = ['Country', 'CPI_rate', 'Inflation_Factor', 'Inflated_UnitPrice',
                                   'Month', 'Quarter', 'Season', 'Customer_Total_Spending',
                                   'Customer_Frequency', 'Avg_Basket_Value', 'Category', 'Category_Demand']
            self.categorical_cols = ['Country', 'Season', 'Category']
            
        except FileNotFoundError as e:
            print(f"File not found: {e}")
            messagebox.showerror("Error", f"File not found: {str(e)}\n\nMake sure these files are in the same directory:\n- decision_tree_model.pkl\n- one_hot_encoder.pkl\n- X_test_with_target.csv")
            return
        except Exception as e:
            print(f"Error loading files: {e}")
            messagebox.showerror("Error", f"Failed to load model or data: {str(e)}")
            return
        
        print("Creating widgets...")
        self.create_widgets()
        print("GUI created successfully")
    
    def create_widgets(self):
        # Title
        title_label = tk.Label(self.root, text="Pricing Effectiveness Prediction", 
                               font=("Arial", 16, "bold"))
        title_label.pack(pady=10)
        
        # Create notebook for tabs
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill="both", expand=True, padx=10, pady=5)
        
        # Tab 1: Manual Input
        manual_frame = ttk.Frame(notebook)
        notebook.add(manual_frame, text="Manual Input")
        self.create_manual_input_tab(manual_frame)
        
        # Tab 2: Select from Test Data
        select_frame = ttk.Frame(notebook)
        notebook.add(select_frame, text="Select from Test Data")
        self.create_select_tab(select_frame)
    
    def create_manual_input_tab(self, parent):
        # Create main frame with sections
        main_frame = ttk.Frame(parent)
        main_frame.pack(fill="both", expand=True, padx=20, pady=20)
        
        # Title
        title_label = tk.Label(main_frame, text="Manual Feature Input", 
                               font=("Arial", 14, "bold"))
        title_label.grid(row=0, column=0, columnspan=4, pady=(0, 20))
        
        # Input fields dictionary
        self.inputs = {}
        self.validation_labels = {}
        
        # Get default values from first row of test data
        default_values = self.get_default_values_from_test_data()
        print(f"Loaded default values: {len(default_values)} fields")
        print(f"CPI_rate: {default_values.get('CPI_rate', 'Not found')}")
        print(f"Country_United Kingdom: {default_values.get('Country_United Kingdom', 'Not found')}")
        
        # Economic Features Section
        economic_frame = ttk.LabelFrame(main_frame, text="Economic Features", padding=15)
        economic_frame.grid(row=1, column=0, columnspan=2, sticky="ew", padx=(0, 10), pady=5)
        
        economic_fields = [
            ("CPI Rate", "CPI_rate", default_values.get('CPI_rate', 4.0), 0, 0, "cpi_required", ""),
            ("Inflation Factor", "Inflation_Factor", default_values.get('Inflation_Factor', 1.04), 0, 1, "required", ""),
            ("Inflated Unit Price ($)", "Inflated_UnitPrice", default_values.get('Inflated_UnitPrice', 2.5), 0, 2, "required", "")
        ]
        
        for label_text, field_name, default_val, r, c, validation_type, validation_msg in economic_fields:
            tk.Label(economic_frame, text=label_text + ":", font=("Arial", 10)).grid(
                row=r*2, column=c*2, sticky="w", padx=5, pady=2)
            
            # Create entry with validation
            vcmd = (self.root.register(lambda value, field=field_name: self.validate_input(value, field, validation_type)), '%P')
            entry = tk.Entry(economic_frame, width=15, font=("Arial", 10), validate="key", validatecommand=vcmd)
            entry.insert(0, str(default_val))
            entry.grid(row=r*2, column=c*2+1, padx=5, pady=2)
            self.inputs[field_name] = entry
            
            # Add validation label in row below
            validation_label = tk.Label(economic_frame, text="", font=("Arial", 8), fg="red")
            validation_label.grid(row=r*2+1, column=c*2, columnspan=2, sticky="w", padx=(5, 0))
            self.validation_labels[field_name] = validation_label
        
        # Time Features Section
        time_frame = ttk.LabelFrame(main_frame, text="Time Features", padding=15)
        time_frame.grid(row=1, column=2, columnspan=2, sticky="ew", padx=(10, 0), pady=5)
        
        time_fields = [
            ("Month", "Month", int(default_values.get('Month', 6)), 0, 0, "month_range", ""),
            ("Quarter", "Quarter", int(default_values.get('Quarter', 2)), 0, 1, "required", ""),
            ("Season", "season_var", None, 1, 0, None, None)
        ]
        
        for label_text, field_name, default_val, r, c, validation_type, validation_msg in time_fields:
            tk.Label(time_frame, text=label_text + ":", font=("Arial", 10)).grid(
                row=r*2, column=c*2, sticky="w", padx=5, pady=2)
            
            if field_name == "season_var":
                default_season = self.get_season_from_encoded(default_values)
                self.season_var = tk.StringVar(value=default_season)
                season_combo = ttk.Combobox(time_frame, textvariable=self.season_var, 
                                           width=13, font=("Arial", 10))
                season_combo['values'] = ["Spring", "Summer", "Winter", "Autumn"]
                season_combo.grid(row=r*2, column=c*2+1, padx=5, pady=2)
            else:
                # Create entry with validation
                vcmd = (self.root.register(lambda value, field=field_name: self.validate_input(value, field, validation_type)), '%P')
                entry = tk.Entry(time_frame, width=15, font=("Arial", 10), validate="key", validatecommand=vcmd)
                entry.insert(0, str(default_val))
                entry.grid(row=r*2, column=c*2+1, padx=5, pady=2)
                self.inputs[field_name] = entry
                
                # Add validation label in row below
                validation_label = tk.Label(time_frame, text="", font=("Arial", 8), fg="red")
                validation_label.grid(row=r*2+1, column=c*2, columnspan=2, sticky="w", padx=(5, 0))
                self.validation_labels[field_name] = validation_label
        
        # Customer Features Section
        customer_frame = ttk.LabelFrame(main_frame, text="Customer Features", padding=15)
        customer_frame.grid(row=2, column=0, columnspan=2, sticky="ew", padx=(0, 10), pady=5)
        
        customer_fields = [
            ("Total Spending ($)", "Customer_Total_Spending", default_values.get('Customer_Total_Spending', 1000), 0, 0, "required", ""),
            ("Purchase Frequency", "Customer_Frequency", int(default_values.get('Customer_Frequency', 50)), 0, 1, "required", ""),
            ("Avg Basket Value ($)", "Avg_Basket_Value", default_values.get('Avg_Basket_Value', 20), 1, 0, "required", ""),
            ("Category Demand", "Category_Demand", int(default_values.get('Category_Demand', 100000)), 1, 1, "required", "")
        ]
        
        for label_text, field_name, default_val, r, c, validation_type, validation_msg in customer_fields:
            tk.Label(customer_frame, text=label_text + ":", font=("Arial", 10)).grid(
                row=r*2, column=c*2, sticky="w", padx=5, pady=2)
            
            # Create entry with validation
            vcmd = (self.root.register(lambda value, field=field_name: self.validate_input(value, field, validation_type)), '%P')
            entry = tk.Entry(customer_frame, width=15, font=("Arial", 10), validate="key", validatecommand=vcmd)
            entry.insert(0, str(default_val))
            entry.grid(row=r*2, column=c*2+1, padx=5, pady=2)
            self.inputs[field_name] = entry
            
            # Add validation label in row below
            validation_label = tk.Label(customer_frame, text="", font=("Arial", 8), fg="red")
            validation_label.grid(row=r*2+1, column=c*2, columnspan=2, sticky="w", padx=(5, 0))
            self.validation_labels[field_name] = validation_label
        
        # Categorical Features Section
        categorical_frame = ttk.LabelFrame(main_frame, text="Categorical Features", padding=15)
        categorical_frame.grid(row=2, column=2, columnspan=2, sticky="ew", padx=(10, 0), pady=5)
        
        # Country selection
        tk.Label(categorical_frame, text="Country:", font=("Arial", 10)).grid(
            row=0, column=0, sticky="w", padx=5, pady=5)
        default_country = self.get_country_from_encoded(default_values)
        self.country_var = tk.StringVar(value=default_country)
        country_combo = ttk.Combobox(categorical_frame, textvariable=self.country_var, 
                                    width=20, font=("Arial", 10))
        countries = ["United Kingdom", "Germany", "France", "EIRE", "Spain", "Netherlands", 
                    "Belgium", "Switzerland", "Portugal", "Australia", "Norway", "Italy",
                    "Channel Islands", "Cyprus", "Sweden", "Austria", "Denmark", "Japan",
                    "Poland", "Israel", "USA", "Hong Kong", "Singapore", "Iceland", 
                    "Canada", "Greece", "Malta", "United Arab Emirates", "European Community",
                    "Bahrain", "Brazil", "South Africa", "Lebanon", "Lithuania", "Czech Republic",
                    "Saudi Arabia", "Unspecified", "RSA"]
        country_combo['values'] = countries
        country_combo.grid(row=0, column=1, padx=5, pady=5)
        
        # Category selection
        tk.Label(categorical_frame, text="Product Category:", font=("Arial", 10)).grid(
            row=1, column=0, sticky="w", padx=5, pady=5)
        default_category = self.get_category_from_encoded(default_values)
        self.category_var = tk.StringVar(value=default_category)
        category_combo = ttk.Combobox(categorical_frame, textvariable=self.category_var, 
                                     width=20, font=("Arial", 10))
        category_combo['values'] = ["Gift", "Seasonal", "Accessories", "Bundle", "Other"]
        category_combo.grid(row=1, column=1, padx=5, pady=5)
        
        # Action Buttons Section
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=3, column=0, columnspan=4, pady=20)
        
        predict_btn = tk.Button(button_frame, text="🔮 Predict Pricing Effectiveness", 
                               command=self.predict_manual,
                               bg="#4CAF50", fg="white", font=("Arial", 12, "bold"),
                               padx=20, pady=10)
        predict_btn.pack(side="left", padx=10)
        
        reset_btn = tk.Button(button_frame, text="🔄 Reset Fields", 
                            command=self.reset_manual_fields,
                            bg="#f44336", fg="white", font=("Arial", 10),
                            padx=15, pady=10)
        reset_btn.pack(side="left", padx=10)
        
        # Result Display Section
        result_frame = ttk.LabelFrame(main_frame, text="Prediction Result", padding=15)
        result_frame.grid(row=4, column=0, columnspan=4, sticky="ew", pady=10)
        
        self.result_label = tk.Label(result_frame, text="Enter values and click Predict to see results", 
                                   font=("Arial", 12), justify="left")
        self.result_label.pack(pady=10)
        
        # Configure grid weights
        main_frame.grid_columnconfigure(0, weight=1)
        main_frame.grid_columnconfigure(1, weight=1)
        main_frame.grid_columnconfigure(2, weight=1)
        main_frame.grid_columnconfigure(3, weight=1)
    
    def get_default_values_from_test_data(self):
        """Extract default values from the first row of test data"""
        try:
            if len(self.test_data) > 0:
                first_row = self.test_data.iloc[0]
                return first_row.to_dict()
            else:
                return {}
        except Exception as e:
            print(f"Error getting default values: {e}")
            return {}
    
    def get_country_from_encoded(self, default_values):
        """Extract country from encoded features"""
        try:
            countries = ["Austria", "Bahrain", "Belgium", "Brazil", "Canada", "Channel Islands", 
                        "Cyprus", "Czech Republic", "Denmark", "EIRE", "European Community", 
                        "Finland", "France", "Germany", "Greece", "Iceland", "Israel", "Italy", 
                        "Japan", "Lebanon", "Lithuania", "Malta", "Netherlands", "Norway", 
                        "Poland", "Portugal", "RSA", "Saudi Arabia", "Singapore", "Spain", 
                        "Sweden", "Switzerland", "USA", "United Arab Emirates", "United Kingdom", 
                        "Unspecified"]
            
            # Check which country is encoded as 1
            for country in countries:
                if default_values.get(f"Country_{country}", 0) == 1:
                    return country
            
            # If no country found, default to United Kingdom
            return "United Kingdom"
        except Exception as e:
            print(f"Error extracting country: {e}")
            return "United Kingdom"
    
    def get_season_from_encoded(self, default_values):
        """Extract season from encoded features"""
        try:
            seasons = ["Spring", "Summer", "Winter"]  # Autumn is dropped as reference
            
            for season in seasons:
                if default_values.get(f"Season_{season}", 0) == 1:
                    return season
            
            # If no season found, it means it's Autumn (the dropped reference category)
            return "Autumn"
        except Exception as e:
            print(f"Error extracting season: {e}")
            return "Autumn"
    
    def get_category_from_encoded(self, default_values):
        """Extract category from encoded features"""
        try:
            categories = ["Bundle", "Gift", "Other", "Seasonal"]  # Accessories is dropped as reference
            
            for category in categories:
                if default_values.get(f"Category_{category}", 0) == 1:
                    return category
            
            # If no category found, default to Other
            return "Other"
        except Exception as e:
            print(f"Error extracting category: {e}")
            return "Other"
    
    def validate_input(self, value, field_name, validation_type):
        """Validate input based on field type"""
        if not value:  # Allow empty values during typing
            return True
        
        try:
            # Check if validation label exists
            if field_name not in self.validation_labels:
                return True
            
            if validation_type == "month_range":
                # Month must be between 1-12
                val = int(value)
                if val < 1 or val > 12:
                    self.validation_labels[field_name].config(text="Must be 1-12")
                    return False
                else:
                    self.validation_labels[field_name].config(text="")
                    return True
                    
            elif validation_type == "cpi_required":
                # CPI must not be 0
                val = float(value)
                if val == 0:
                    self.validation_labels[field_name].config(text="Cannot be 0")
                    return False
                else:
                    self.validation_labels[field_name].config(text="")
                    return True
                    
            elif validation_type == "required":
                # Just check if it's a number (any value allowed)
                float(value)
                self.validation_labels[field_name].config(text="")
                return True
                    
            else:
                return True
                
        except ValueError:
            if field_name in self.validation_labels:
                if validation_type == "month_range":
                    self.validation_labels[field_name].config(text="Must be 1-12")
                elif validation_type == "cpi_required":
                    self.validation_labels[field_name].config(text="Cannot be 0")
                else:
                    self.validation_labels[field_name].config(text="Required")
            return False
    
    def validate_all_fields(self):
        """Validate all input fields before prediction"""
        errors = []
        
        # Check all numeric fields have values (no type validation, just check if not empty)
        for field_name, entry in self.inputs.items():
            value = entry.get().strip()
            if not value:
                errors.append(f"{field_name} cannot be empty")
                if field_name in self.validation_labels:
                    self.validation_labels[field_name].config(text="Required")
            else:
                # Check month range and CPI_rate not being 0
                if field_name == "Month":
                    try:
                        val = int(value)
                        if val < 1 or val > 12:
                            errors.append("Month must be between 1-12")
                            if field_name in self.validation_labels:
                                self.validation_labels[field_name].config(text="Must be 1-12")
                    except ValueError:
                        errors.append("Month must be a valid number")
                elif field_name == "CPI_rate":
                    try:
                        val = float(value)
                        if val == 0:
                            errors.append("CPI Rate cannot be 0")
                            if field_name in self.validation_labels:
                                self.validation_labels[field_name].config(text="Cannot be 0")
                    except ValueError:
                        errors.append("CPI Rate must be a valid number")
                else:
                    # Clear any validation messages for other fields
                    if field_name in self.validation_labels:
                        self.validation_labels[field_name].config(text="")
        
        # Check categorical dropdowns (just ensure they have values)
        if not hasattr(self, 'country_var') or not self.country_var.get():
            errors.append("Country must be selected")
        
        if not hasattr(self, 'season_var') or not self.season_var.get():
            errors.append("Season must be selected")
            
        if not hasattr(self, 'category_var') or not self.category_var.get():
            errors.append("Category must be selected")
        
        return len(errors) == 0, errors
    
    def reset_manual_fields(self):
        """Reset all manual input fields to default values"""
        try:
            # Reset numeric fields to defaults
            defaults = {
                'CPI_rate': 4.0,
                'Inflation_Factor': 1.04,
                'Inflated_UnitPrice': 2.5,
                'Month': 6,
                'Quarter': 2,
                'Customer_Total_Spending': 1000,
                'Customer_Frequency': 50,
                'Avg_Basket_Value': 20,
                'Category_Demand': 100000
            }
            
            for field_name, default_val in defaults.items():
                if field_name in self.inputs:
                    self.inputs[field_name].delete(0, tk.END)
                    self.inputs[field_name].insert(0, str(default_val))
                    # Clear validation messages
                    if field_name in self.validation_labels:
                        self.validation_labels[field_name].config(text="")
            
            # Reset categorical fields
            self.country_var.set("United Kingdom")
            self.season_var.set("Summer")
            self.category_var.set("Other")
            
            # Clear result
            self.result_label.config(text="Fields reset to default values", fg="blue")
            
        except Exception as e:
            print(f"Error resetting fields: {e}")
    
    def create_select_tab(self, parent):
        # Create frame for selection
        select_frame = ttk.Frame(parent)
        select_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Sample selection
        tk.Label(select_frame, text="Select Sample Index:").grid(row=0, column=0, padx=5, pady=5)
        self.sample_var = tk.IntVar(value=0)
        sample_spinbox = tk.Spinbox(select_frame, from_=0, to=len(self.test_data)-1, 
                                   textvariable=self.sample_var, width=10)
        sample_spinbox.grid(row=0, column=1, padx=5, pady=5)
        
        # Show sample button
        show_btn = tk.Button(select_frame, text="Show Sample", command=self.show_sample)
        show_btn.grid(row=0, column=2, padx=5, pady=5)
        
        # Predict sample button
        predict_btn = tk.Button(select_frame, text="Predict Sample", command=self.predict_sample,
                               bg="#2196F3", fg="white")
        predict_btn.grid(row=0, column=3, padx=5, pady=5)
        
        # Random sample button
        random_btn = tk.Button(select_frame, text="Predict Random Sample", command=self.predict_random_sample,
                              bg="#FF9800", fg="white")
        random_btn.grid(row=0, column=4, padx=5, pady=5)
        
        # Text widget to display sample data
        tk.Label(select_frame, text="Sample Data:").grid(row=1, column=0, columnspan=4, sticky="w", pady=(10,5))
        
        text_frame = ttk.Frame(select_frame)
        text_frame.grid(row=2, column=0, columnspan=4, sticky="nsew", pady=5)
        
        self.sample_text = tk.Text(text_frame, height=20, width=80)
        scrollbar_text = ttk.Scrollbar(text_frame, orient="vertical", command=self.sample_text.yview)
        self.sample_text.configure(yscrollcommand=scrollbar_text.set)
        
        self.sample_text.pack(side="left", fill="both", expand=True)
        scrollbar_text.pack(side="right", fill="y")
        
        # Result label for sample prediction
        self.sample_result_label = tk.Label(select_frame, text="", font=("Arial", 12, "bold"))
        self.sample_result_label.grid(row=3, column=0, columnspan=4, pady=10)
        
        # Configure grid weights
        select_frame.grid_rowconfigure(2, weight=1)
        select_frame.grid_columnconfigure(0, weight=1)
    
    def preprocess_input(self, numeric_data, country, season, category):
        """Preprocess input data to match the already encoded test data format"""
        try:
            # Start with numeric features
            input_dict = {
                'CPI_rate': [numeric_data['CPI_rate']],
                'Inflation_Factor': [numeric_data['Inflation_Factor']],
                'Inflated_UnitPrice': [numeric_data['Inflated_UnitPrice']],
                'Month': [numeric_data['Month']],
                'Quarter': [numeric_data['Quarter']],
                'Customer_Total_Spending': [numeric_data['Customer_Total_Spending']],
                'Customer_Frequency': [numeric_data['Customer_Frequency']],
                'Avg_Basket_Value': [numeric_data['Avg_Basket_Value']],
                'Category_Demand': [numeric_data['Category_Demand']]
            }
            
            # Add encoded country features (all countries except first one which is dropped)
            countries = ["Austria", "Bahrain", "Belgium", "Brazil", "Canada", "Channel Islands", 
                        "Cyprus", "Czech Republic", "Denmark", "EIRE", "European Community", 
                        "Finland", "France", "Germany", "Greece", "Iceland", "Israel", "Italy", 
                        "Japan", "Lebanon", "Lithuania", "Malta", "Netherlands", "Norway", 
                        "Poland", "Portugal", "RSA", "Saudi Arabia", "Singapore", "Spain", 
                        "Sweden", "Switzerland", "USA", "United Arab Emirates", "United Kingdom", 
                        "Unspecified"]
            
            for c in countries:
                input_dict[f"Country_{c}"] = [1.0 if c == country else 0.0]
            
            # Add encoded season features (Spring, Summer, Winter - Autumn is dropped)
            seasons = ["Spring", "Summer", "Winter"]
            for s in seasons:
                input_dict[f"Season_{s}"] = [1.0 if s == season else 0.0]
            
            # Add encoded category features (Bundle, Gift, Other, Seasonal - Accessories is dropped)
            categories = ["Bundle", "Gift", "Other", "Seasonal"]
            for cat in categories:
                input_dict[f"Category_{cat}"] = [1.0 if cat == category else 0.0]
            
            # Create DataFrame
            input_df = pd.DataFrame(input_dict)
            
            # Ensure columns match exactly the model's expected features
            for col in self.feature_columns:
                if col not in input_df.columns:
                    input_df[col] = 0
            
            # Reorder columns to match the exact order from training
            input_df = input_df[self.feature_columns]
            
            return input_df
            
        except Exception as e:
            print(f"Error in preprocessing: {e}")
            raise e
    
    def predict_manual(self):
        try:
            # Validate all fields first
            is_valid, errors = self.validate_all_fields()
            
            if not is_valid:
                error_msg = "Please fix the following errors:\n\n" + "\n".join(errors[:5])  # Show first 5 errors
                if len(errors) > 5:
                    error_msg += f"\n... and {len(errors) - 5} more errors"
                messagebox.showerror("Validation Error", error_msg)
                self.result_label.config(text="Please fix validation errors", fg="red")
                return
            
            # Get numeric inputs with proper data type conversion
            numeric_data = {}
            for field_name, entry in self.inputs.items():
                value = entry.get().strip()
                
                # Convert to appropriate data type based on field
                if field_name in ["Month", "Quarter", "Customer_Frequency", "Category_Demand"]:
                    # These are integers in the original data but model expects float
                    numeric_data[field_name] = float(int(value))
                else:
                    # These are floats
                    numeric_data[field_name] = float(value)
            
            # Get categorical inputs
            country = self.country_var.get()
            season = self.season_var.get()
            category = self.category_var.get()
            
            # Preprocess input using the same pipeline as training
            input_df = self.preprocess_input(numeric_data, country, season, category)
            
            # Add missing features that the model expects
            missing_features = {
                'Quantity': 1.0,
                'UnitPrice': numeric_data.get('Inflated_UnitPrice', 2.5),
                'Avg_Product_Price': numeric_data.get('Inflated_UnitPrice', 2.5),
                'Price_Deviation': 0.0,
                'Relative_Price': 1.0,
                'Discount_Proxy': 0
            }
            
            # Combine features
            all_features = {**input_df.iloc[0].to_dict(), **missing_features}
            input_df = pd.DataFrame([all_features])
            
            # Reorder columns to match model's expected feature names
            model_features = self.model.feature_names_in_
            input_df = input_df[model_features]
            
            # Make prediction
            prediction = self.model.predict(input_df)[0]
            probability = self.model.predict_proba(input_df)[0]
            
            # Display result
            result_text = f"✅ Prediction: {'Effective' if prediction == 1 else 'Not Effective'}\n"
            result_text += f"📊 Confidence: {max(probability):.2%}\n"
            result_text += f"📈 P(Effective): {probability[1]:.2%}\n"
            result_text += f"📉 P(Not Effective): {probability[0]:.2%}"
            
            self.result_label.config(text=result_text, fg="green" if prediction == 1 else "orange")
            
        except Exception as e:
            print(f"Prediction error: {e}")
            messagebox.showerror("Prediction Error", f"Error making prediction: {str(e)}")
            self.result_label.config(text="Prediction failed", fg="red")
    
    def show_sample(self):
        try:
            index = self.sample_var.get()
            if 0 <= index < len(self.test_data):
                sample = self.test_data.iloc[index]
                
                # Display sample data
                self.sample_text.delete(1.0, tk.END)
                sample_str = f"Sample Index: {index}\n"
                sample_str += f"Actual Pricing Effectiveness: {sample['Pricing_Effectiveness']}\n\n"
                sample_str += "Features:\n"
                
                for col in self.test_data.columns:
                    if col != 'Pricing_Effectiveness':
                        sample_str += f"{col}: {sample[col]}\n"
                
                self.sample_text.insert(1.0, sample_str)
            else:
                messagebox.showwarning("Invalid Index", "Please enter a valid sample index.")
        except Exception as e:
            messagebox.showerror("Error", f"Error showing sample: {str(e)}")
    
    def predict_sample(self):
        try:
            index = self.sample_var.get()
            if 0 <= index < len(self.test_data):
                self.make_sample_prediction(index)
            else:
                messagebox.showwarning("Invalid Index", "Please enter a valid sample index.")
        except Exception as e:
            print(f"Sample prediction error: {e}")
            messagebox.showerror("Prediction Error", f"Error making prediction: {str(e)}")
    
    def make_sample_prediction(self, index):
        try:
            # Get sample data (excluding target)
            sample = self.test_data.iloc[index]
            sample_features = sample.drop('Pricing_Effectiveness')
            
            # Add missing features that the model expects
            missing_features = {
                'Quantity': 1.0,
                'UnitPrice': sample.get('Inflated_UnitPrice', 2.5),
                'Avg_Product_Price': sample.get('Inflated_UnitPrice', 2.5),
                'Price_Deviation': 0.0,
                'Relative_Price': 1.0,
                'Discount_Proxy': 0
            }
            
            # Combine features
            all_features = {**sample_features.to_dict(), **missing_features}
            input_df = pd.DataFrame([all_features])
            
            # Reorder columns to match model's expected feature names
            model_features = self.model.feature_names_in_
            input_df = input_df[model_features]
            
            # Make prediction
            prediction = self.model.predict(input_df)[0]
            probability = self.model.predict_proba(input_df)[0]
            
            actual = sample['Pricing_Effectiveness']
            
            # Display result
            result_text = f"Sample Index: {index}\n"
            result_text += f"Actual: {'Effective' if actual == 1 else 'Not Effective'}\n"
            result_text += f"Predicted: {'Effective' if prediction == 1 else 'Not Effective'}\n"
            result_text += f"Correct: {'✓' if prediction == actual else '✗'}\n\n"
            result_text += f"Confidence: {max(probability):.2%}\n"
            result_text += f"Probability (Effective): {probability[1]:.2%}\n"
            result_text += f"Probability (Not Effective): {probability[0]:.2%}"
            
            color = "green" if prediction == actual else "orange"
            self.sample_result_label.config(text=result_text, fg=color)
            
        except Exception as e:
            print(f"Sample prediction error: {e}")
            messagebox.showerror("Prediction Error", f"Error making prediction: {str(e)}")
    
    def predict_random_sample(self):
        try:
            import random
            index = random.randint(0, len(self.test_data) - 1)
            self.sample_var.set(index)
            self.make_sample_prediction(index)
        except Exception as e:
            print(f"Random prediction error: {e}")
            messagebox.showerror("Prediction Error", f"Error making random prediction: {str(e)}")

if __name__ == "__main__":
    try:
        print("Starting GUI...")
        root = tk.Tk()
        app = PricingEffectivenessGUI(root)
        print("GUI initialized, starting main loop...")
        root.mainloop()
    except Exception as e:
        print(f"Error in main: {e}")
        import traceback
        traceback.print_exc()
