# Early Feature Fusion (EFF) Extractor

The EFF-extractor works on multi-modality ground control point (GCP) feature extraction based on multi-source data inputs. The input data sources include primarily imagery data (e.g. Vexcel satellite imagery), VPD point clouds and/or VPD aligned features, as well as conflation state (map data).

## Present feature coverages

| feature | code | geo type | suffix |
|---|---|---|---|
| road boundary | rb | LineString | _rb.geojson |
| lane marking | lm | LineString| _lm.goejson|
|||||


## Quick start guide

1. For **road boundary** only feature extraction, set `FEATURE_MODE=rb` in `docker-compose.yml`. This experiment will produce road boundary feature in LineString type and road surface in binary mask. In this extraction mode, configuration file `runs/eff_rb_job_01.yaml` will be used.

2. For **lane marking and road boundary** combined feature extraction, set `FEATURE_MODE=lm` in `docker-compose.yml`. The EFF extractor in this mode will use configuration file `runs/eff_rb_lm_job_01.yaml`. Besides the road boundary and road surface results, lane boundary feature will be produced in LineString with the following attributes:
    - dash lane boundary marking
    - solid boundary marking
    - white color
    - yellow color

Start EFF extractor docker by:

```bash
docker compose up eff-app-prod --build
```

After the extractor is up and listen to new messages, send job request to the prescribed SQS. An exemplary body of job request message is as follows:

```JSON
{
  "tileId": "55744_36398",
  "runId": "5edd4035-c995-4bc7-851d-0a7c5a54897a_92226_20240702010107",
  "featureType": "rb",
  "featureSubType": ["road boundary", "road_surface", "lane_marking"],
  "sources": [
    {
      "name": "OIS",
      "catalog": "",
      "catalogLayer": "",
      "url": "https://ois.had.in.somewhere.com/api/rest/v1/wms/getMap/bbox/{0}/width/{1}/height/{1}/format/png?imageryType=VEXCEL&resolutionType=LOW&apikey=<APIKEY>>&smApiKey=<SMAPIKEY>&oisUser=<USER>",
      "s3Bucket": "",
      "campaignId": "",
      "imageryType": "VEXCEL",
      "enabled": true
    },
    {
      "name": "VPD_PC",
      "catalog": "",
      "catalogLayer": "",
      "url": "",
      "s3Bucket": "eff-data",
      "campaignId": "1444",
      "imageryType": "",
      "enabled": true,
      "s3Prefix": "stagging/campaigns/1444/sfes_vpd_pc"
    },
    {
      "name": "VPD_FT",
      "catalog": "",
      "catalogLayer": "",
      "url": "",
      "s3Bucket": "eff-data",
      "campaignId": "1444",
      "imageryType": "",
      "enabled": true,
      "s3Prefix": "stagging/campaigns/1444/sfes_vpd_ft"
    },
    {
      "name": "MAP_FT",
      "catalog": "",
      "catalogLayer": "",
      "url": "",
      "s3Bucket": "",
      "campaignId": "",
      "imageryType": "",
      "enabled": false
    }
  ],
  "featureFileOutputPath": "/app/local_cache",
  "featureVizOutputPath": "/app/test_out",
  "OutputS3Bucket": "eff-data",
  "OutputS3Prefix": "stagging/campaigns/1444/extractions/",
  "skipped": false,
  "tileBoundingBox": [
    47.01443930276005, 11.508865356445312, 47.016780074152244,
    11.512298583984375
  ]
}
```
Where for the OIS url, `APIKEY`, `SMAPIKEY` and `USER` parameter shall be provided accordingly to allow correct OIS access.

An exemplary OIS url looks like: https://ois.had.in.somewhere.com/api/rest/v1/wms/getMap/bbox/11.093273162841797,48.37301433624582,11.097049713134766,48.37552295501823/width/1408/height/1408/format/png?imageryType=VEXCEL&resolutionType=LOW&apikey=F3jU64NIUIbwkGPDfGphprDZgOhwGo57Ze_kdiensaM&smApiKey=17c80983-eb58-4093-baab-e820dea12341&oisUser=CONFLATTION

The **bbox** defines the geospatial region for this tile. It is important to set width and height to 1408 for EFF extractors.

For the above example, the preprocessed VPD data are assumed to be available on S3 data caching bucket:

- VPD point cloud: `s3://eff-data/stagging/campaigns/1444/sfes_vpd_pc`
- VPD aggregation features (optional) : `s3://eff-data/stagging/campaigns/1444/sfes_vpd_ft`

The above values in the message body should be changed accordingly based on your project data caching settings. The result will be uploaded to S3 bucket according to the fields **OutputS3Bucket** and **OutputS3Prefix** prescribed in the input message. For the above example, the result will be saved to `s3://eff-data/stagging/campaigns/1444/extractions`.

Before executing docker compose run, the following environmental variables need to be available to allow proper AWS access:
- AWS_ACCESS_KEY_ID
- AWS_SECRET_ACCESS_KEY

In the `docker-compose.yml`, set `FEATURE_MODE=lm` will process lane marking and road boundary together in one pass. Configuration file `runs/eff_rb_lm_job_01.yaml` will be automatically triggered. Setting `FEATURE_MODE=rb` will process road boundary only. Configuration file `runs/eff_rb_job_01.yaml` will be used.

Pay attention to `data.aws` fileds and make sure they are set according to your AWS account inforation, most importantly the `input_queue_name`. The `aws_s3_bucket`, `aws_s3_prefix`, and `aws_s3_pred_prefix` fields can be ignored if you have the correct SQS message payloads.

The recommended EC2 instance is **g4dn.xlarge**.