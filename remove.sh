CURRENT=`pwd`
BASENAME=`basename "$CURRENT"`
cd ..
echo "--> Copying to new dir ${BASENAME}_PUBLIC..."
rsync -av --progress ${BASENAME}/* ${BASENAME}_PUBLIC --exclude .git --exclude remove.sh --exclude remove_sols.py --exclude env --exclude __pycache__ --exclude _copy_needle_files.py --exclude .DS_Store --exclude *.pyc --exclude *.sh --exclude build --exclude *.so
cd ${BASENAME}
echo "--> Removing solutions there..."
python3 remove_sols.py ../${BASENAME}_PUBLIC
echo "--> The public homework version is in ../${BASENAME}_PUBLIC"
