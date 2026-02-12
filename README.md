# price-forecasting

Collaboration between Gasunie and a team of RUG students to create an algorithm to forecast day-ahead electricity prices in the Netherlands.


## Deployment
From root folder, build container by running:
```bash
docker compose up --build
```

Once the image has been built, it can be respinned via:
```bash
docker compose up
```

### API

Access OpenAPI's swagger by navigating on a browser to [localhost:8090](http://localhost:8090/docs) .