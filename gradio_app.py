import gradio as gr
import matplotlib.pyplot as plt
import pandas as pd
import pickle

# Load trained model and dataset
model = pickle.load(open('LinearRegressionModel.pkl', 'rb'))
car = pd.read_csv('Cleaned_Car_data.csv')


# Function to filter car models based on selected manufacturer
def update_car_models(selected_company):
  filtered_cars = car[car['company'] == selected_company]['name'].unique()
  car_list = sorted(filtered_cars.tolist())
  return gr.Dropdown(choices=car_list, value=car_list[0])


# Helper function to find similar cars in dataset for comparison
def get_similar_cars(company, name):
  matching_cars = car[(car['company'] == company) & (car['name'] == name)]

  # If exact model matches are low, fallback to company matches
  if len(matching_cars) == 0:
    matching_cars = car[car['company'] == company]

  # Pick top 3 matching rows
  selected_columns = ['name', 'year', 'kms_driven', 'fuel_type', 'Price']
  similar_sample = matching_cars[selected_columns].head(3).copy()
  similar_sample.columns = [
      'Model',
      'Year',
      'KM Driven',
      'Fuel',
      'Actual Price (₹)',
  ]
  return similar_sample


# Main function to predict price and generate dashboard analytics
def predict_car_price(company, name, year, fuel_type, kms_driven):
  # Create input dataframe for model prediction
  input_data = pd.DataFrame(
      [[name, company, int(year), int(kms_driven), fuel_type]],
      columns=['name', 'company', 'year', 'kms_driven', 'fuel_type'],
  )

  # Get prediction from model
  predicted_price = model.predict(input_data)[0]

  # 1. Calculate 5-year depreciation graph (8% annual loss)
  years = [2026, 2027, 2028, 2029, 2030, 2031]
  future_prices = []

  for i in range(6):
    price_in_year = predicted_price * ((0.92) ** i)
    future_prices.append(price_in_year / 100000)  # Convert to Lakhs

  # Plot dark theme line graph using Matplotlib
  fig, ax = plt.subplots(figsize=(6, 3))
  fig.patch.set_facecolor('#111827')
  ax.set_facecolor('#1F2937')

  ax.plot(
      years,
      future_prices,
      marker='o',
      color='#818CF8',
      linewidth=2,
      markersize=6,
  )
  ax.set_title('5-Year Price Depreciation', color='white', fontsize=11)
  ax.set_xlabel('Year', color='white')
  ax.set_ylabel('Price (₹ in Lakhs)', color='white')
  ax.tick_params(colors='white')
  ax.grid(True, linestyle='--', alpha=0.3)
  plt.tight_layout()

  # 2. Get similar listings from original dataset
  similar_table = get_similar_cars(company, name)

  # 3. Calculate simple price impact factors
  car_age = 2026 - int(year)
  age_loss = car_age * 25000
  km_loss = (int(kms_driven) / 10000) * 12000

  explanation = (
      f'• **Age Impact:** Estimated -₹{age_loss:,.0f} drop for {car_age} years of'
      ' vehicle age.\n'
      f'• **Usage Impact:** Estimated -₹{km_loss:,.0f} drop for'
      f' {kms_driven:,} km driven.\n'
      '• **Brand & Engine Factor:** Calculated using One-Hot Encoded'
      f' values for {company} ({fuel_type}).'
  )

  formatted_price = f'₹{round(predicted_price, 2):,}'
  return formatted_price, fig, similar_table, explanation


# Create Gradio interface using Blocks
with gr.Blocks(theme=gr.themes.Soft()) as demo:
  gr.Markdown('# 🚗 Car Price Predictor & Analytics Dashboard')

  with gr.Row():
    # Left Column: User Inputs
    with gr.Column():
      gr.Markdown('### ⚙️ Vehicle Details')
      company_list = sorted(car['company'].unique().tolist())
      company_input = gr.Dropdown(
          company_list, label='Select Manufacturer', value=company_list[0]
      )

      initial_models = sorted(
          car[car['company'] == company_list[0]]['name'].unique().tolist()
      )
      model_input = gr.Dropdown(
          initial_models, label='Select Car Model', value=initial_models[0]
      )

      year_input = gr.Number(label='Purchase Year', value=2018)
      fuel_input = gr.Radio(
          car['fuel_type'].unique().tolist(), label='Fuel Type', value='Petrol'
      )
      kms_input = gr.Number(label='Kilometers Driven', value=30000)

      submit_btn = gr.Button('Predict Price', variant='primary', size='lg')

    # Right Column: Prediction Results
    with gr.Column():
      gr.Markdown('### 📊 Valuation Results')
      price_output = gr.Textbox(
          label='Predicted Resale Price', interactive=False
      )
      plot_output = gr.Plot(label='Depreciation Projection')

  gr.Markdown('---')

  # Bottom Row: Extra Features
  with gr.Row():
    with gr.Column():
      gr.Markdown('### 🔍 Key Price Factors')
      explain_output = gr.Markdown('Click *Predict Price* to view factors.')

    with gr.Column():
      gr.Markdown('### 🛒 Similar Dataset Benchmark Listings')
      table_output = gr.Dataframe(interactive=False)

  # Event listeners to trigger functions
  company_input.change(
      fn=update_car_models, inputs=company_input, outputs=model_input
  )
  submit_btn.click(
      fn=predict_car_price,
      inputs=[company_input, model_input, year_input, fuel_input, kms_input],
      outputs=[price_output, plot_output, table_output, explain_output],
  )

# Launch app
demo.launch(inbrowser=True)