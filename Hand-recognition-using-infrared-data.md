# Dataset:
 * Train - 4000 samples for each class
 * Test - 1700 samples for each class
 * Validation - 1000 samples for each class

## Cross validation attempts
### Attempt 1 
`model = Sequential()
model.add(Conv2D(32, (3, 3), input_shape=(250, 250, 1))                                                                                                                                     )
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Conv2D(32, (3, 3)))
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Conv2D(64, (3, 3)))
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Flatten())
model.add(Dense(64))
model.add(Activation('relu'))
model.add(Dropout(0.5))
model.add(Dense(2))
model.add(Activation('softmax'))

model.compile(loss='categorical_crossentropy',
              optimizer='rmsprop',
              metrics=['accuracy'])

history = model.fit(X_train, Y_train,
          batch_size=8,
          epochs=1,
          verbose=1,
          #validation_data=(X_test, Y_test),
          shuffle=True
          )
* Result: loss: 0.7077 - acc: 0.5025
`

# Try to:
* modify number of layers
* modify filters size
* modify flatten layers
* change loss function
* change optimizer

