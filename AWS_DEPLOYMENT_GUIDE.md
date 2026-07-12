# AWS Deployment Guide

This guide deploys the Heart Disease FastAPI project to AWS Elastic Beanstalk using Docker.

## Why Elastic Beanstalk?

Elastic Beanstalk is the simplest AWS option for this assignment because it can deploy a Dockerized web API, create the EC2/load balancer environment, provide health monitoring, and give you a public URL.

AWS App Runner would normally be simple too, but AWS documentation says App Runner is no longer open to new customers. Since this is a new AWS account, use Elastic Beanstalk.

## Prerequisites

Install these on your laptop:

- Git
- Docker Desktop
- Python 3.11 or 3.12
- AWS CLI
- EB CLI

Install EB CLI:

```bash
pip install awsebcli
```

Configure AWS CLI:

```bash
aws configure
```

Use:

- AWS Access Key ID
- AWS Secret Access Key
- Default region, for example `ap-south-1`
- Output format: `json`

## Step 1: Test Locally

From the project folder:

```bash
pip install -r requirements.txt
python -m src.train
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Open:

```text
http://127.0.0.1:8000/docs
```

Test `/predict` with this JSON:

```json
{
  "age": 63,
  "sex": 1,
  "cp": 3,
  "trestbps": 145,
  "chol": 233,
  "fbs": 1,
  "restecg": 0,
  "thalach": 150,
  "exang": 0,
  "oldpeak": 2.3,
  "slope": 0,
  "ca": 0,
  "thal": 1
}
```

Take a screenshot of the successful `/predict` response.

## Step 2: Test Docker Locally

```bash
docker build -t heart-disease-api .
docker run --rm -p 8000:8000 heart-disease-api
```

Open:

```text
http://127.0.0.1:8000/health
http://127.0.0.1:8000/docs
http://127.0.0.1:8000/metrics
```

Take screenshots of Docker running and the API response.

## Step 3: Initialize Elastic Beanstalk

From the project folder:

```bash
eb init
```

Suggested answers:

- Region: choose your region, for example `ap-south-1`
- Application name: `heart-disease-mlops`
- Platform: `Docker`
- Set up SSH: `No` unless your instructor requires it

## Step 4: Create AWS Environment

```bash
eb create heart-disease-mlops-env --single
```

This creates an Elastic Beanstalk environment and deploys the Docker container. It may take several minutes.

Check status:

```bash
eb status
eb health
```

Open the deployed API:

```bash
eb open
```

Your deployed URL will look similar to:

```text
http://heart-disease-mlops-env.eba-xxxx.ap-south-1.elasticbeanstalk.com
```

Test:

```text
http://your-elastic-beanstalk-url/health
http://your-elastic-beanstalk-url/docs
http://your-elastic-beanstalk-url/metrics
```

Use Swagger UI at `/docs` to test `/predict`.

## Step 5: Screenshots for Assignment

Capture these screenshots:

- AWS Elastic Beanstalk environment health page
- AWS Elastic Beanstalk public URL
- `/health` endpoint in browser
- `/docs` Swagger UI page
- Successful `/predict` response
- `/metrics` Prometheus output

Save them in:

```text
screenshots/
```

## Step 6: Add URL to Report

In `reports/final_report.md` and `reports/final_report.docx`, replace the placeholder with your real AWS URL.

Example:

```text
Deployed API URL:
http://heart-disease-mlops-env.eba-xxxx.ap-south-1.elasticbeanstalk.com
```

## Step 7: Clean Up After Submission

To avoid AWS charges after your assignment is submitted:

```bash
eb terminate heart-disease-mlops-env
```

Confirm when asked.

