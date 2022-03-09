# 2.1. Rule based machine learning overview

### definition of machine learning

* 경험 E에 의해서 배울 수 있다 
* 특정 과제 T를 수행을 할 수 있다.
* 경험 E이 늘면 과제 T를 더 잘 수행 P해낼 수 있다.

**More experience -> more thumbtack toss, more prior knowledge**

## A perfect world for rule based learning

![image](https://user-images.githubusercontent.com/101063108/157004159-ea13f7da-8e9a-4cae-8162-a34b5b45c420.png)

경험E : 여러 관측들

과제T : Temp, Humid, Wind, Water, Forecast -> EnjoySport

.

완벽한 세상에 대한 가정

> 관측의 오류는 없음. 일관적이지 않은 관측도 없음.

> 랜덤적인 요소가 없음.

> 시스템을 완전하게 설명할 수 있는 정보들을 다 수집함.


어떠한 factor가 가장 큰 영향을 미치는걸까?


### Fuction Approximation

다양한 정보들을 바탕으로 실제와 같은 결과를 만들어내는 것.  

Machnie Learning은 더 나은 근사 함수를 만들내려는 노력이다.

PAC learning과 비슷 : 낮은 오류를 만들어내는 것.

instance **X** : example -> 앞에서의 경우엔 4개의 instance가 있다고 말할 수 있다.

    * feature O: input값 <sunny, warm, normal, strong, warm, same>
    * label Y: 실제 판단의 결과 <Yes>

이 **X**를 여러개 모아놓은 것이 Training Dataset **D**

Hypotheses **H** : 이 함수라면은 현실과 동일하게 작동할 것이라는 가설 설정

    h1 : <Sunny, Warm,? ,? ,?, Same> -> Yes
    여러개의 hypotheses가 가능하다.

Target Function **c**

    진짜 함수, 알지 못하지만 목표로 하여 알아내야 하는 함수
    H를 c로 만들어주어야 한다.

![image](https://user-images.githubusercontent.com/101063108/157284223-f0dcc023-8c12-4079-959d-1e3915e931f1.png)

x1 : h1, h2, h3 모두 해당

x2 : h1, h2에만 해당

x3 : h1, h3에만 해당

    h1은 h2, h3에 비해 general하고, h2와 h3는 h1에 비해 specific하다고 말할 수 있는데,
    general하다면 instance space가 더 크고, specific하다면 instance space가 더 작다.


# 2.2. Introduction to Rule Based Algorithm

## Find-S Algorithm

![image](https://user-images.githubusercontent.com/101063108/157349881-8b152230-90ba-499f-8634-10f47dac1f03.png)

> Instance (positive한 사례들)
* x1 : <Sunny, Warm, Normal, Strong, Warm, Same>
* x2 : <Sunny, Warm, Normal, Light, Warm, Same>
* x3 : <Sunny, Warm, Normal, Strong, Warm, Change>

> Hypotheses
* h0 = <Ø, Ø, Ø, Ø, Ø, Ø>
* h1 : <Sunny, Warm, Normal, Strong, Warm, Same>
* h1,2,3 : <Sunny, Warm, Normal, ?, Warm, Same>
* h1,2,3, 4 : <Sunny, Warm, Normal, ?, Warm, ?>

![image](https://user-images.githubusercontent.com/101063108/157393138-933200b1-81a8-4b28-9239-8a80122c5c3e.png)

