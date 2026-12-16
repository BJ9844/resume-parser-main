# Resume Parser - How AI Reads You

A web app made with Django. You upload your resume as a PDF and it shows which job titles different machine learning models think it matches. You can change your skills and see how the result changes, and there is a dashboard with charts.

## How to install

You need Python 3.14.

1. Download the project and open the folder in a terminal.

```
git clone https://github.com/BJ9844/resume-parser-main.git
cd resume-parser-main
```

2. Make a virtual environment.

```
python -m venv venv
venv\Scripts\activate
```

On Mac or Linux use `source venv/bin/activate`.

3. Install the packages.

```
pip install -r requirements.txt
```

4. Make your `.env` file.

```
copy .env.example .env
```

On Mac or Linux use `cp .env.example .env`.

5. Set up the database and train the models.

```
python manage.py migrate
python -m resume.ml.train_model
```

6. Run the app.

```
python manage.py runserver
```

Open http://127.0.0.1:8000 in your browser.

## AI text models (optional)

For the "Generative reading" buttons:

```
pip install -r requirements-genai.txt
python -m resume.genai.flan --per-class 20 --epochs 2
hf download HuggingFaceTB/SmolLM2-135M-Instruct --exclude "onnx/*" --exclude "runs/*"
```
