# ThinkTwice

    image -> nano -> confident? -> yes: answer
                        no -> time and memory ok? -> yes: small
                                                     no: nano's answer

    thinktwice/config.py      paths and settings
    thinktwice/models.py      loads a model, times each prediction
    thinktwice/monitor.py     free memory
    thinktwice/controller.py  switching logic
    evaluate.py               threshold on val, results on test
    predict.py                one image (run evaluate.py first)

Run from the folder that holds `data/` and `runs/`:

    pip install ultralytics psutil
    python evaluate.py
    python predict.py image.png 50
