# fintrack is a Qt desktop app, not a napari plugin or a web app

fintrack runs on single lab PCs next to their GPU, needs smooth playback of 500-800 fps recordings and a labeling
window built into the app, so it is a PySide6 desktop app. A napari plugin would have given point labeling for free
but makes a step-by-step workflow clumsy and keeps labeling in a separate viewer; a local web app adds a server and
a browser for a single-user tool. Consequence: all logic lives in a UI-free core package so a different front end
remains possible.
